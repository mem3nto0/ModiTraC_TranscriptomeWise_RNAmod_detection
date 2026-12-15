import argparse
import tensorflow as tf
import numpy as np
import os
import pysam
import pod5
from remora import io , refine_signal_map
from Analyze_data_NN_V5  import NN_analyzer
from Utils_Prediction import build_remora_index, remora_reads_for_transcript_fast, extract_fasta_headers, create_mod_cover_tsv_file
import gc
import glob
import shutil
import ctypes
from tqdm import tqdm
import resource

# =========================
# ModiTraC Prediction Script using the terminal
# =========================

def main():

    # Argument parser for command line inputs
    parser = argparse.ArgumentParser(description='ModiTraC Prediction Script')
    parser.add_argument('--model_path', type=str, required=True, help='Path to the trained model')
    parser.add_argument('--pod5', type=str, required=True, help='Path to pod5 folder')
    parser.add_argument('--bam_file', type=str, required=True, help='Path of the aligned Bam file')
    parser.add_argument('--kmer_table', type=str, required=True, help='Path of the kmer table (ONT kmer model)')
    parser.add_argument('--reference', type=str, required=True, help='Fasta file reference used for the transcript alignment')
    parser.add_argument('--variable', type=int, nargs=4, default=[0, 200, 5, 400], help='vector of three element (for example 0 200 5 600). they are: 1) ' \
    'start index; 2) N reads to analyze; 3) mod. frequency treshold; 4) Number of transcrips to analyze simultaneously')
    parser.add_argument('--output_path', type=str, required=True, help='Path to save the predictions')
    parser.add_argument('--rewrite', type=lambda x: x.lower() == 'true', default=True,
                    help='Overwrite existing output files (default: True). Set --rewrite False to keep existing ones.')
    parser.add_argument("--prob_cutoff", type=float, nargs=1, default=[0.8], help='probability cutoff for a base to be called modified')
    parser.add_argument('--start_idx', type=int, nargs=1, default=[0], help="starting reference group index for the analysis")

    args = parser.parse_args()

    """     """
    # === inreases the limit or reads to handle for high pod5 files ===
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(hard, 65536), hard))

    # === assign and initialize the variables ===

    pod5_path = args.pod5
    bam_path = args.bam_file
    model_path = args.model_path
    reference_path = args.reference
    kmer_table_path = args.kmer_table
    tsv_saving_path = args.output_path + "/ModiTraC_analysis.tsv"
    npz_saving_path = args.output_path + "/ModiTraC_analysis.npz"
    prob_cutoff = args.prob_cutoff
    starting_idx = args.start_idx[0]

    if not all([model_path, kmer_table_path, reference_path]):
        print("Error: Ensure NN folder, kmer-level table, and fasta file are selected for analysis initialization.")
        return

    # === initiate the remora refiner and the NN model ===

    sig_map_refiner = refine_signal_map.SigMapRefiner(
                kmer_model_filename=kmer_table_path,
                do_rough_rescale=True,
                scale_iters=0,
                do_fix_guage=True)

    NN_model = tf.keras.models.load_model(model_path, compile = False)

    input_shapes = NN_model.input_shape
    output_shape = NN_model.output_shape


    Variables = (args.variable[0], # start index
                 args.variable[1], # N reads to analyze
                 int(input_shapes[0][1]), # chunck size
                 int(input_shapes[1][1]) # max sequence length
                 )

    total_mod = output_shape[2] - 1

    headers = extract_fasta_headers(args.reference)

    model_path = model_path.rstrip('/')   # remove trailing slash
    basename = os.path.basename(model_path)
    basename = os.path.splitext(basename)[0]
    prefix = basename.split('_')[-1]  # get the last part after the last underscore
    labels_plot = prefix.split('-')

    # === per-batch saving: no large array kept in RAM during the run ===
    # Each batch result (~5 MB) is written as its own .npz and closed immediately
    # so the OS can evict those pages. At the end, all batches are merged.
    batch_save_dir = os.path.join(args.output_path, "batch_results")
    os.makedirs(batch_save_dir, exist_ok=True)

    # small dummy reference used only to pass len(reference)=4000 into NN_analyzer
    ref_length_dummy = 5000 # !!! ALLERT! need to check the max reference lenght or rethink the problem !!! 

    # === check if pod5 folder is loaded ===
    if not pod5_path or not bam_path:
        print("Error: POD5 folder or BAM file for analysis not selected.")
        return

    # here i have to put a flag --rewrite maybe?
    # === If file already exists, delete it to start fresh ===
    if args.rewrite and os.path.exists(tsv_saving_path):
        if os.path.exists(tsv_saving_path):
            os.remove(tsv_saving_path)
            print(f"Deleted existing file: {tsv_saving_path}")
    

    # ==== start the pre-steps before the ModiTraC prediction ====

    bam = pysam.AlignmentFile(bam_path, "rb") # read the bam file

    # pod5_dr = pod5.DatasetReader(pod5_path, index=True) # init the pod5 reader
    pod5_dr = pod5.DatasetReader(pod5_path, index=True) # init the pod5 reader
    bam_fh = io.ReadIndexedBam(bam_path) # init the bam file reader

    read_index = build_remora_index(bam_fh)

    all_selected_reads = []

    for transcript in headers:

        reads, count = remora_reads_for_transcript_fast(bam, transcript, read_index, N_reads= Variables[1], start_index= Variables[0])
        all_selected_reads.append(reads)

    bam.close()

    del read_index # remove the read_index becasue it can take a lof of memory.
    gc.collect()

    # === calculate total steps for complete analysis ===

    max_steps = args.variable[3]
    S_steps = 0

    if len(headers) < max_steps:

        Increment = len(headers)
        Total_steps = int(len(headers)/Increment)

    else:

        Increment = max_steps
        Total_steps = int(len(headers)/Increment)

    if len(headers) % Increment != 0:

        Total_steps = Total_steps + 1

    for i in tqdm(range(starting_idx, Total_steps), desc="ModiTraC analysis", unit="batch"): 

        S_steps = i*Increment
        E_steps = S_steps + Increment

        read_ids_analysis = all_selected_reads[S_steps : E_steps]

        batch_result, Coveerage_all = NN_analyzer(Variables,
                                    pod5_dr,
                                    bam_fh,
                                    read_ids_analysis,
                                    sig_map_refiner,
                                    NN_model,
                                    ref_length_dummy,
                                    total_mod,
                                    prob_cutoff)

        # save this batch immediately and close — OS can evict pages right away
        batch_path = os.path.join(batch_save_dir, f"batch_{i:04d}.npz")
        np.savez(batch_path, results=batch_result.astype('float16'))

        create_mod_cover_tsv_file(batch_result, headers[S_steps:E_steps], args.variable[2] / 100, Coveerage_all, labels_plot, tsv_saving_path)

        del batch_result, Coveerage_all

        # --- CLEAN MEMORY ---
        gc.collect()
        ctypes.CDLL("libc.so.6").malloc_trim(0)   # return freed glibc pages to OS

        # Periodically clear the entire TF/CUDA session to release the GPU BFC
        # allocator pool (it never shrinks otherwise → VRAM fills → kernel crash).
        # The model is reloaded right after; results are already safe in the memmap.
        if (i + 1) % 50 == 0:
            del NN_model
            gc.collect()
            tf.keras.backend.clear_session()
            ctypes.CDLL("libc.so.6").malloc_trim(0)
            NN_model = tf.keras.models.load_model(model_path, compile=False)

    # === merge all batch .npz files into one final .npz for the visualizer ===
    print("Merging batch results …")
    batch_files = sorted(glob.glob(os.path.join(batch_save_dir, "batch_*.npz")))
    all_results = np.concatenate(
        [np.load(f)['results'] for f in batch_files], axis=0)
    np.savez(npz_saving_path, results=all_results, headers=np.array(headers, dtype=object))
    del all_results
    shutil.rmtree(batch_save_dir)

    np.savetxt(args.output_path + "/ModiTraC_modification_labels.txt", labels_plot, delimiter='\t', fmt='%s')

    print("Analysis finished")


if __name__ == "__main__":
    main()
