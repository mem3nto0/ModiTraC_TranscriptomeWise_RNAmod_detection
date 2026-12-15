## Training data creation for ModiTraC

Inside the folder, there is the file randomer_data_generation.py that was created to generate training data for ModiTraC.

Compared to the previous version, this file can handle both multiple positions and multiple folders at the same time.
Inside the file, several comments show what to change to obtain the designed training data. It can handle IVT and modified
oligos.

This program has to be used inside WSL environment or Linux because Remora is used during the process.


# general info

This program can handle yes multiple folders, but the oligos reference structure used for the alignment
has to be the same. Otherwise, the user has to analyze each oligo separately. 

We give an example of what we intend when we say "oligos reference structure":

ref_1

                     Unmodified base                   modified base
                          |                                  |
         AACTTTATATAATTAT(A)GATACATACTACATCATCACATCGATCGATC(m6A)ACCAGTAGCAGCAGTAGCAT       

As you can see, there is the unmodified (A) at position X and the modified (m6A) base at position Y.
If you have a set of references that have all of them with the unmodified position in X and the modified position in Y,
Then you can run the program one time, and it will create the training data for all the references in one run.

If this is not the case, each reference has to be analyzed individually.
