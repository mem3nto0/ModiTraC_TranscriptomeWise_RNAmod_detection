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
3) ModiDeC2_Analyzer.py : This software is a GUI for control VS condition RNA differential modification detection at both the genome and transcriptome levels.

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

IMPORTANT: ModiDeC2_prediction.py uses Remora, which in a Linux-based library. The other two program can run on Windows.

## ModiDeC2_prediction

