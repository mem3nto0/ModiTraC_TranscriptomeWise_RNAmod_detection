import numpy as np
import pandas as pd
import os

# === function added the 2025/11/19. pre-process bam file and reads for multi transcripts analysis ===

def build_remora_index(bam_fh):
    """
    Build dictionary {read_id: order_index} from bam_fh.read_ids.
    Do this ONCE per dataset. Very fast.
    """
    return {rid: i for i, rid in enumerate(bam_fh.read_ids)}


def remora_reads_for_transcript_fast(bam, transcript, read_index, N_reads=200 , start_index = 0):
    """
    Return:
       - up to N_reads read IDs mapped to this transcript (Remora ordering)
       - total number of mapped primary reads for this transcript
    """

    cap = 10 * N_reads
    mapped = []

    # Collect mapped reads efficiently
    try:
        # Fast path: indexed BAM
        for r in bam.fetch(transcript):
            if r.is_unmapped or r.is_secondary or r.is_supplementary:
                continue
            qn = r.query_name
            if qn in read_index:
                mapped.append(qn)
                if len(mapped) >= cap:
                    break
                
    except ValueError:
        # Slow fallback: BAM not indexed -> full scan
        for r in bam.fetch(until_eof=True):
            if (
                r.reference_name == transcript and
                not (r.is_unmapped or r.is_secondary or r.is_supplementary)
            ):
                qn = r.query_name
                if qn in read_index:
                    mapped.append(qn)
                    if len(mapped) >= cap:
                        break

    # Sort by Remora ordering using dictionary O(1) lookups
    mapped.sort(key=lambda rid: read_index[rid])

    end_index = start_index + N_reads

    final_mapped = mapped[start_index:end_index]

    total_reads = len(final_mapped)

    if total_reads == 0:
        return [], 0

    else:

        # Take first N_reads
        return final_mapped, total_reads
    

"""
/// take the list of the header from the fasta file /////
"""

def extract_fasta_headers(fasta_file):
    headers = []
    with open(fasta_file, 'r') as file:
        for line in file:
            if line.startswith('>'):
                header = line.strip().lstrip('>')
                headers.append(header)
    
    return headers

"""
save a tsv file with the coverage and the modification percentage for each position of the transcript.
the positions are filtered by the stochiometry filter.
"""

def create_mod_cover_tsv_file(data, head, filter_value, coverage_matrix, labels_plot, saving_path):
    """
    Appends filtered transcript modification + coverage results to a TSV file.
    Safe for transcriptome-wide looping.
    """

    head = np.array(head)
    mask = data >= 0.01

    rows, positions, mod_indices = np.where(mask)

    if len(rows) == 0:
        return

    mod_freq = data[rows, positions, mod_indices]
    coverage = coverage_matrix[rows, positions]

    df = pd.DataFrame({
        "transcript": [h.split("|")[0] for h in head[rows]],
        "position_0": positions,
        "position_1": positions + 1,
        "mod_frequency": mod_freq,
        "coverage": coverage,
        "mod_label": [labels_plot[i] for i in mod_indices]
    })

    # this is a trick to keep unmodified positions.
    df.loc[df["mod_frequency"] < filter_value, "mod_frequency"] = 0.0 # filter noise to zero, keep coverage

    write_header = not os.path.exists(saving_path)

    df.to_csv(
        saving_path,
        sep="\t",
        index=False,
        mode='a' if not write_header else 'w',
        header=write_header,
    )

    # Force flush to disk for crash safety
    fd = os.open(saving_path, os.O_RDWR)
    os.fsync(fd)
    os.close(fd)
