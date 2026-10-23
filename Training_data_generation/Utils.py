import pysam
import os
import numpy as np

#/// take the list of the header from the fasta file /////

def extract_fasta_headers(fasta_file):
    headers = []
    with open(fasta_file, 'r') as file:
        for line in file:
            if line.startswith('>'):
                header = line.strip().lstrip('>')
                headers.append(header)
    
    return headers


#/// creates a folder for the momentary bam file to analyze /////

def prepare_output_folder(folder):
    if os.path.exists(folder):
        # Clear the folder (remove existing files)
        for file in os.listdir(folder):
            file_path = os.path.join(folder, file)
            os.remove(file_path)
    else:
        os.makedirs(folder)


#/// create a momentary .bam file for the analysis of a single reference. ////

def extract_reference(input_bam, reference, output_folder):
    output_bam = os.path.join(output_folder, "momentary.bam")

    # Open input BAM
    bamfile = pysam.AlignmentFile(input_bam, "rb")

    # Open output BAM (this overwrites if it exists)
    with pysam.AlignmentFile(output_bam, "wb", template=bamfile) as outbam:
        for read in bamfile.fetch(reference):
            outbam.write(read)

    # Index the BAM file for convenience (some tools need it)
    pysam.index(output_bam)

    print(f"Extracted {reference} into {output_bam}")

# /////// replace randomer with corresponding sequence ////

def Replace_randomer_seq(basecall_seq, randomer_motif):

    # // for loop for checking first index of alignment ///

    for index, char in enumerate(basecall_seq):
        if char == 'N':
            start = index
            break            

    new_sequence = basecall_seq[:start] + randomer_motif + basecall_seq[start + len(randomer_motif):]
      
    return new_sequence

def Extract_segment_signal_info(Raw_signal, Signal_onehot):

    index_bases = np.where(np.any(Signal_onehot != 0, axis=-1))[0]

    index_bases = np.concatenate([index_bases, [len(Signal_onehot)]])

    Signal_info_table = np.zeros([len(index_bases) - 1, 3])

    # extract the mean value, standard deviation and dwell time
    for i in range(len(index_bases) - 1):

        signal_info = np.zeros(3)

        start = index_bases[i]
        end = index_bases[i + 1]

        signal_info[0] = np.mean(Raw_signal[start:end]) # mean value per base
        signal_info[1] = np.std(Raw_signal[start:end]) # standard dievatin value per base
        signal_info[2] = (end - start) / 60 # dwell time value per base

        Signal_info_table[i] = signal_info

    return Signal_info_table
