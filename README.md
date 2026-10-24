# ModiDeC2_TranscriptomeWise_RNAmod_detection

ModiDeC2 is the new version of our software, which has a new architecture that allows the AI model
to detect RNA modifications in a transcriptome-wise manner. ModiDeC2 can be, in theory, retrained
for any type of RNA modification because our pipeline uses oligos having modified and unmodified nucleotides
surrounded by degenerate (or random) N bases. This allows the neural network to learn RNA modification
on a large scale of different conditions and k-mer combinations.

In this version, we provide two ModiDeC2 models (see NN_models folder):

1) ModiDeC2_m6A (DRACH)
2) ModiDeC2_m1A

This new version of the software is divided into three parts:

1) ModiDeC2_prediction.py : it is a prompt command line to let analyze your pod5 + basecaled BAM file with ModiDeC2
2) ModiDeC2_Visualizer.py : This software is a GUI that lets you screen the ModiDeC2 analysis transcript by transcript.
3) ModiDeC2_Analyzer.py : This software is a GUI for control VS condition differential RNA modification detection at both the genome and transcriptome levels.

The three codes are explained in more detail below.

## Requirements and Installation

ModiDeC2 uses simple libraries such as NumPy and TensorFlow. It also uses the pre-compiled library "ont-remora" from ONT.
Here below is a list of the libraries used for ModiDeC creation:

     python == 3.10.14
     TensorFlow == 2.15
     pyqt5 == 5.15.11
     matplotlib == 3.9.1
     numpy == 1.26.4 
     ont-remora == 3.2.0 

We also suggest using the following line of code in the prompt to install C and C++ interpreters.

     sudo apt install gcc -y

IMPORTANT: ModiDeC2_prediction.py uses Remora, which is a Linux-based library. The other two programs can run on Windows.

## ModiDeC2_prediction

To analyze the data using ModiDeC2, use the following command line:

     python3 "path/ModiDeC_2_model" \
     --pod5 "Pod5_folder_path" \
     --bam_file "Bam_file_path\your_file.bam" \
     --kmer_table "path_kmer_table\kmer_table.txt" \
     --reference "reference_path\your_reference.fasta" \
     --output_path "Saving_folder_path"

Important: the reference can be different from the reference used to basecall the data. For example, if you basecalled your data
with a FASTA file having ref_1 and ref_2, you can create a new FASTA file having only ref_2 and let ModiDeC2 analyze your data.
ModiDeC2 will automatically analyze the reads aligned only to the ref_2. In this way, the user can decide to analyze a fraction
or the entire batch depending on what he needs.

There are three other flags that can be set:

     --variable
     --rewrite
     --prob_cutoff

In detail, they do the following:

--variable (default 0 200 5 400): sets of 4 integers that decide for each transcript: 1) starting index read, per transcript, to use for the analysis; 2) how many reads to use;
3) threshold value where single-base predictions (stoichiometry values) are considered noise and are discarded. 4) how many references to analyze together in one time. This
variable is more linked to prediction speed. All the references inside the FASTA file will be analyzed in any case.

--rewrite (default false): This is a variable that rewrites the ModiDeC2 output, deleting previous analyses in the saving folder. You can turn it on by setting the value to True, 
and the results will be concatenated.

--prob_cutoff: threshold value for the ModiDeC2 probability confidence on the single prediction. For m6A we suggest using 0.94, and for m1A 0.75.


After the analysis, ModiDeC2 will generate a MOdiDeC_analysis.npz file and MOdiDeC_analysis.tsv file inside the saving folder. the .npz file contains the raw output, without
applying the threshold value (third integer, in the --variable input), while the .tsv file is the output filtered by the threshold. Additionally, inside the saving folder,
a .txt file is saved. This TXT file records the RNA modification label used for the analysis.

## ModiDeC2_visualizer

We created this GUI to explore, in a simple way, the ModiDeC2 analysis. The GUI requires 

