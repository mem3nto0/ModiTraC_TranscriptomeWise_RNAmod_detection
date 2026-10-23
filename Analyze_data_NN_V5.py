import numpy as np
from remora import io
from Utility_NN_analyzer import Coverage_analysis, Extract_segment_signal_info
import multiprocessing as mp
import gc


# =========================================================================
# The analysis is split in two halves:
#
#   NN_analyzer_prepare  -> CPU/IO: pod5 + BAM read, resquiggle, build arrays
#   NN_analyzer_predict  -> GPU:    model.predict + reconstruction
#
# The read loading uses mp.Pool because measurement on the real dataset showed:
#   - pod5_dr.get_read() returns a cheap lazy handle (~2 ms); the signal is
#     actually pulled off disk later, inside from_pod5_and_alignment()
#   - remora's resquiggle holds the GIL, so THREADS MAKE IT SLOWER
#     (measured 0.5-0.78x vs sequential at 2-16 threads)
#   - separate processes get both a private GIL and concurrent I/O
#
# Reads are processed in windows of PREFETCH_WINDOW. The earlier version
# prefetched every read of the batch and used pool.map, which held the whole
# batch plus an unpickled copy of every result in the parent - that is what
# OOM-killed it. Windowing bounds the memory without touching the parallelism.
# =========================================================================

PREFETCH_WINDOW = 2000   # reads prefetched + handed to the pool at a time
N_WORKERS       = 8

g_sig_map_refiner = None
g_prefetched_pod5 = []
g_prefetched_bam  = []
g_chunck_size     = None


def process_by_index(idx):
    """Must be at module level for mp.Pool. Reads the globals the fork copied."""
    try:
        pod5_read = g_prefetched_pod5[idx]
        bam_read  = g_prefetched_bam[idx]
        flip = not bam_read.is_reverse
        read_obj = io.Read.from_pod5_and_alignment(pod5_read, bam_read, reverse_signal=flip)
        read_obj.ref_seq = read_obj.ref_seq.replace("U", "T")
        read_obj.set_refine_signal_mapping(g_sig_map_refiner, ref_mapping=True)
        start_of_mapping = read_obj.extract_ref_reg(
            read_obj.ref_reg.adjust(start_adjust=0, end_adjust=read_obj.ref_reg.len))
        return {
            "chuncks_per_read": int(len(start_of_mapping.norm_signal) / g_chunck_size) + 1,
            "raw_signal":       start_of_mapping.norm_signal,
            "Start_to_end":     start_of_mapping.seq_to_sig_map,
            "Position_adj":     start_of_mapping.ref_reg.start,
            "ends_ref":         start_of_mapping.ref_reg.len,
            "sequence":         start_of_mapping.seq,
        }

    except Exception:
        return None


def NN_analyzer_prepare(variables,
                    pod5_dr,
                    bam_fh,
                    read_id,
                    sig_map_refiner):

    global g_sig_map_refiner, g_prefetched_pod5, g_prefetched_bam, g_chunck_size

    pod5_dr.threads = 64

    # assign segmentation values

    chunck_size = variables[2]
    max_seq_len = variables[3]

    # ========= flat read IDs, in transcript order =============

    flat_read_ids = []
    for t in range(len(read_id)):
        for name_id in read_id[t]:
            flat_read_ids.append(name_id)

    # === collect all the variables with parallel ===

    chuncks_per_read = []
    raw_signals = []
    Start_to_end = []
    Position_adj = []
    ends_ref = []
    sequences = []
    ok_flags = []          # one bool per read, same order as flat_read_ids

    g_sig_map_refiner = sig_map_refiner
    g_chunck_size     = chunck_size

    for w_start in range(0, len(flat_read_ids), PREFETCH_WINDOW):

        window = flat_read_ids[w_start : w_start + PREFETCH_WINDOW]

        # prefetch this window only. get_read gives a lazy handle, the workers
        # pull the signal off disk in parallel.

        g_prefetched_pod5 = []
        g_prefetched_bam  = []

        for rid in window:
            try:
                g_prefetched_pod5.append(pod5_dr.get_read(rid))
                g_prefetched_bam.append(bam_fh.get_first_alignment(rid))
            except Exception:
                g_prefetched_pod5.append(None)
                g_prefetched_bam.append(None)

        # the globals must be set before the Pool is built: fork snapshots here.
        # imap streams the results instead of materialising them all at once.

        with mp.Pool(processes=N_WORKERS) as pool:
            for r in pool.imap(process_by_index, range(len(window)), chunksize=16):
                if r is None:
                    ok_flags.append(False)
                else:
                    ok_flags.append(True)
                    chuncks_per_read.append(r["chuncks_per_read"])
                    raw_signals.append(r["raw_signal"])
                    Start_to_end.append(r["Start_to_end"])
                    Position_adj.append(r["Position_adj"])
                    ends_ref.append(r["ends_ref"])
                    sequences.append(r["sequence"])

        # drop this window's handles as globals, not just locally
        g_prefetched_pod5 = []
        g_prefetched_bam  = []
        gc.collect()

    # remove the reads that failed, keeping read_id consistent with the lists

    idx = 0
    for t in range(len(read_id)):
        failed_ids = []
        for name_id in read_id[t]:
            if not ok_flags[idx]:
                failed_ids.append(name_id)
            idx += 1
        for fid in failed_ids:
            read_id[t].remove(fid)

    reads_per_transcript = [len(read_id[t]) for t in range(len(read_id))]

    # === Generate the training data ====

    base_dict = {"A":1, "C":2, "G":3, "T":4}

    X_train = np.zeros([int(np.sum(chuncks_per_read)),chunck_size], dtype="float32")
    X_train_2 = np.zeros([int(np.sum(chuncks_per_read)),max_seq_len, 4], dtype="float32")
    X_train_3 = np.zeros([int(np.sum(chuncks_per_read)),max_seq_len, 3], dtype="float32")
    Non_overlap_idxs =  np.zeros(len(chuncks_per_read) ,dtype="int")

    Track_chunks = 0

    for i in range (len(chuncks_per_read)): #len(chuncks_per_read)

        N_chunck = int(chuncks_per_read[i])

        # generate the raw signal Input_1

        Single_raw = raw_signals[i]
        Matrix_raw = np.reshape(Single_raw[:chunck_size*(N_chunck-1)], ((N_chunck-1), chunck_size))
        Matrix_raw = np.concatenate((Matrix_raw, Single_raw[-chunck_size:, np.newaxis].T) , axis = 0)

        start_chunk = Track_chunks
        end_chunk = start_chunk + N_chunck
        X_train[start_chunk:end_chunk,:] = Matrix_raw

        # generate the raw signal Input_2

        seq = sequences[i]
        S_start_to_end = Start_to_end[i]
        seq_len = len(seq)
        bases_onehot = np.zeros([len(Single_raw), 4 + 1])

        positions = np.array(S_start_to_end[:seq_len], dtype=int)
        positions = np.clip(positions, 0, len(bases_onehot) - 1)
        base_indices = np.array([base_dict.get(b, 0) for b in seq])
        bases_onehot[positions, base_indices] = 1

        Matrix_seq = np.reshape(bases_onehot[:chunck_size*(N_chunck-1),:], ((N_chunck-1), chunck_size, 5))
        Matrix_seq = np.concatenate((Matrix_seq, bases_onehot[np.newaxis, - chunck_size:, :]) , axis = 0)
        Matrix_seq = Matrix_seq[:,:,1:]

        for k in range(N_chunck):

            single_raw = Matrix_raw[k]
            chunk = Matrix_seq[k]                          # shape (400, 5)
            nonzero_rows = np.any(chunk != 0, axis= 1)      # boolean mask of nonzero rows
            filtered = chunk[nonzero_rows]                 # keep only nonzero rows

            # Truncate or pad to exactly 40 rows
            n = min(len(filtered), max_seq_len)
            X_train_2[Track_chunks + k, :n, :] = filtered[:n]
            signal_info_matrix = Extract_segment_signal_info(single_raw, chunk)
            X_train_3[Track_chunks + k, :n, :] = signal_info_matrix[:n,:]

        # collect overlap value for next analysis

        if (len(Single_raw) - chunck_size*(N_chunck-1)) > 0:

            not_overlap_fragment = Matrix_seq[-1,
                                                -(len(Single_raw) - chunck_size*(N_chunck-1)):, # maybe to check again
                                            :]

            non_zero_frag = np.any(not_overlap_fragment != 0, axis= 1)
            Non_overlap_idxs[i] = int(len(not_overlap_fragment[non_zero_frag]))

        else:

            Non_overlap_idxs[i] = 0


        Track_chunks = Track_chunks + N_chunck

    # the raw signals and the signal-to-sequence maps are only needed to build
    # the arrays above. Dropping them here frees them before the NN runs.

    del raw_signals, Start_to_end

    return {
        "X_train":             X_train,
        "X_train_2":           X_train_2,
        "X_train_3":           X_train_3,
        "Non_overlap_idxs":    Non_overlap_idxs,
        "chuncks_per_read":    chuncks_per_read,
        "Position_adj":        Position_adj,
        "ends_ref":            ends_ref,
        "sequences":           sequences,
        "reads_per_transcript": reads_per_transcript,
    }


def NN_analyzer_predict(prepared,
                    variables,
                    model,
                    ref_length,
                    labels_mod,
                    prob_cutoff):

    max_seq_len = variables[3]

    X_train             = prepared["X_train"]
    X_train_2           = prepared["X_train_2"]
    X_train_3           = prepared["X_train_3"]
    Non_overlap_idxs    = prepared["Non_overlap_idxs"]
    chuncks_per_read    = prepared["chuncks_per_read"]
    Position_adj        = prepared["Position_adj"]
    ends_ref            = prepared["ends_ref"]
    sequences           = prepared["sequences"]
    reads_per_transcript = prepared["reads_per_transcript"]

    Final_results_all = np.zeros((len(reads_per_transcript), ref_length, labels_mod))
    Coveerage_all = np.zeros((len(reads_per_transcript), ref_length))

    # === Analyze the data with the NN ===

    X_total ={"Input_1": X_train[:,:,np.newaxis],
                "Input_2": X_train_2[:,:,:,np.newaxis],
                    "Input_3": X_train_3[:,:,:,np.newaxis]}


    if X_train.shape[0] == 0:
        print("empty batch, skipping prediction")
        return Final_results_all, Coveerage_all

    prediction = model.predict(X_total , batch_size = 256, verbose = 0)

    # === Reconstruct the Analysis on Reference ====

    chunck_start = 0
    Global_start = 0
    Start = 0
    End = 0

    for t in range(len(reads_per_transcript)):

        chunck_end = chunck_start + reads_per_transcript[t]

        partial_chuncks = chuncks_per_read[chunck_start:chunck_end]
        partial_Position_adj = Position_adj[chunck_start:chunck_end]
        partial_ends_ref = ends_ref[chunck_start:chunck_end]
        partial_seq = sequences[chunck_start:chunck_end]

        reference_track_mod = np.zeros([ref_length, labels_mod]) # matrix to track the modification
        Track_coverage = np.zeros([ref_length])

        N_miss = 0
        Track_reconstruction = 0

        for i in range (len(partial_chuncks)):

            Start = Global_start + Track_reconstruction
            End = Start + partial_chuncks[i]

            # generate a long vector for the analysis
            Seq_analyzed = np.reshape(prediction[Start:(End -1),:,:], (((End -1) - Start)*max_seq_len,labels_mod + 1) )

            #use the input for the masking of the analysis
            Seq_track = np.reshape(X_train_2[Start:(End -1),:,:], (((End -1) - Start)*max_seq_len,4) )

            # this two lines are important:
            nonzero_rows = np.any(Seq_track != 0, axis= 1) # generate a mask of non-zero elements
            Seq_analyzed = Seq_analyzed[nonzero_rows] # select only the non-zero elemts from the mask. reduce dimention

            # --- corrected extraction of the last chunk's non-overlapping predicted rows ---
            # find mask / count of non-zero rows actually stored for this chunk (adjuste, 28-10-2025)

            num_tail = int(Non_overlap_idxs[chunck_start + i])

            if num_tail <= 0:
                # nothing to append
                Last_chunk_preds = np.zeros((0, prediction.shape[-1]))

            else:
                last_chunk_pred = prediction[End - 1, :, :]
                last_chunk_input = X_train_2[End - 1, :, :]

                # mask valid (non-padded) rows
                valid_mask = np.any(last_chunk_input != 0, axis=1)

                # number of real rows
                n_valid = int(np.count_nonzero(valid_mask))

                if n_valid == 0:
                    # last chunk is entirely padding
                    Last_chunk_preds = np.zeros((0, prediction.shape[-1]))

                else:

                    last_chunk_pred = last_chunk_pred[valid_mask]
                    Last_chunk_preds = last_chunk_pred[-num_tail:]

            # append safely
            if Last_chunk_preds.shape[0] > 0:
                Seq_analyzed = np.concatenate((Seq_analyzed, Last_chunk_preds), axis=0)

            # analyze the results form the NN and generate the stochiometry Matrix

            if (len(Seq_analyzed) - len(partial_seq[i])) != 0:

                N_miss += 1

            else:

                #Track the coverage
                Track_coverage[int(partial_Position_adj[i]): int(partial_Position_adj[i]) +  int(partial_ends_ref[i])] += 1

                try:

                    where_mod = np.where(Seq_analyzed[:,1:] >= prob_cutoff)[0] # here you can select a filter

                    if len(where_mod) > 1:

                        for j in range (len(where_mod)):

                            mod_type = np.where(Seq_analyzed[where_mod[j],1:] == np.max(Seq_analyzed[where_mod[j],1:]))[0]
                            reference_track_mod[where_mod[j] + int(partial_Position_adj[i]), mod_type] += 1

                    else:

                        mod_type = np.where(Seq_analyzed[where_mod[0],1:] == np.max(Seq_analyzed[where_mod[0],1:]))[0]
                        reference_track_mod[where_mod[0] + int(partial_Position_adj[i]), mod_type] += 1

                except:

                    None

            Track_reconstruction = Track_reconstruction + partial_chuncks[i]

        Global_start = End
        N_tot_analyzed = reads_per_transcript[t] - N_miss

        Final_results = Coverage_analysis(N_tot_analyzed, reference_track_mod, Track_coverage, threshold = 20)

        Final_results_all[t, :, :] = Final_results
        Coveerage_all[t,:] = Track_coverage
        chunck_start = chunck_end

    return Final_results_all, Coveerage_all


def NN_analyzer(variables,
                    pod5_dr,
                    bam_fh,
                    read_id,
                    sig_map_refiner,
                    model,
                    ref_length,
                    labels_mod,
                    prob_cutoff):
    """Sequential entry point: prepare and predict back to back."""

    prepared = NN_analyzer_prepare(variables, pod5_dr, bam_fh, read_id, sig_map_refiner)

    return NN_analyzer_predict(prepared, variables, model, ref_length, labels_mod, prob_cutoff)
