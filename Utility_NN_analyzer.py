import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
try:
    from remora import io   # only process_read needs remora
except ImportError:         # e.g. on Windows with Signal_analyzer instead
    io = None
import pod5
import traceback

# /// coverage function V2
def Coverage_analysis(N_max, Data, Track_coverage, threshold = 20):

    N_max = max(1,N_max)
    Filtered_covarage = Track_coverage[ Track_coverage > 1]  

    mean = np.mean(Filtered_covarage)
   
    if Filtered_covarage.size == 0:
        return Data / N_max          # empty transcript -> zero
    
    if mean > threshold:

        mask = np.where((Track_coverage >= threshold), 1, 0)

        Division_factor = N_max*(1 - (1 - Track_coverage/N_max)*mask)
        Final_results = Data / (Division_factor[:,np.newaxis] + 0.001)

    else:

        Final_results = Data / N_max

    return Final_results

    
# === process read function for parallelization (unchanged) ===

def process_read(name_id, pod5_dr, sig_map_refiner, bam_path, chunck_size):

    bam_fh = io.ReadIndexedBam(bam_path)
    bam_read = bam_fh.get_first_alignment(name_id)
    pod5_read = pod5_dr.get_read(name_id)

    try:

        flip = not bam_read.is_reverse

        read_analysed = io.Read.from_pod5_and_alignment(pod5_read, bam_read, reverse_signal=flip)
        read_analysed.ref_seq = read_analysed.ref_seq.replace("U", "T")
        read_analysed.set_refine_signal_mapping(sig_map_refiner, ref_mapping=True)

        start_of_mapping = read_analysed.extract_ref_reg(
            read_analysed.ref_reg.adjust(start_adjust=0, end_adjust=read_analysed.ref_reg.len)
        )

        return {
            "chuncks_per_read": int(len(start_of_mapping.norm_signal) / chunck_size) + 1,
            "raw_signal": start_of_mapping.norm_signal,
            "Start_to_end": start_of_mapping.seq_to_sig_map,
            "Position_adj": start_of_mapping.ref_reg.start,
            "ends_ref": start_of_mapping.ref_reg.len,
            "sequence": start_of_mapping.seq,
        }

    except Exception as e:
        print(f"Failed read {name_id}: {e}")
        traceback.print_exc()
        return None


def Extract_segment_signal_info(Raw_signal, Signal_onehot):
    """
    Vectorized with np.add.reduceat instead of a Python per-base loop.

    Original: O(N) Python iterations with repeated slice copies for mean/std.
    Now:      two vectorized passes (sum, sum-of-squares) over the full signal,
              no slice copies, proper cache locality.
    """
    index_bases = np.where(np.any(Signal_onehot != 0, axis=-1))[0]

    if len(index_bases) == 0:
        return np.zeros((0, 3))

    index_bases = np.concatenate([index_bases, [len(Signal_onehot)]])
    n_bases = len(index_bases) - 1
    starts  = index_bases[:-1]
    lengths = np.diff(index_bases).astype(np.float64)

    # Single-pass sums and sum-of-squares (no slice copies)
    sums    = np.add.reduceat(Raw_signal.astype(np.float64), starts)
    sums_sq = np.add.reduceat(Raw_signal.astype(np.float64) ** 2, starts)

    means = sums / lengths
    # clamp to 0 before sqrt to guard against floating-point rounding errors
    stds  = np.sqrt(np.maximum(sums_sq / lengths - means ** 2, 0.0))

    Signal_info_table = np.empty((n_bases, 3))
    Signal_info_table[:, 0] = means
    Signal_info_table[:, 1] = stds
    Signal_info_table[:, 2] = lengths / 60.0 # division per 60 is to change the time scale

    return Signal_info_table
