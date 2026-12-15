#%%

from Remora_resquigle_generate_data_randomer import Remora_resquigle_Generation_data_randomer
import numpy as np
import pandas as pd
import os
import glob

"""
====================================================

This program creates training data for ModiTraC.
This version can handle both randomer data (after betta filtering) and classical data with no randomer regions.
This version can handle multiple folder at the same time.

====================================================
"""

# =========== Path for the main folder containg the demux barcoded folders ======

"""
====================================================

This folder contains the folder that you want to use to create the training data.
what you need to have inside:

1) betta analysis folder (optional, if you have randomer data)
2) the aligned bam file (if you want to analyze randomer data, follow the istruction from betta to align the data)
3) the reference fasta file used for the alignment (if you want to analyze randomer data, follow the istruction from betta to align the data)

====================================================
"""


main_folder = "/mnt/f/folder_for_training"
main_folder_list = os.listdir(main_folder)

# ===== Select the save path =====

save_path ="/mnt/e/Save_path_for_training_data"

# ===== Select the pod5 path =====

pod5_path = "/mnt/f/pod5_folder"

# === load the level table file for the resquigle ===

level_table_file = "/9mer_levels_RNA.txt"

# === create the modidication variables for the resquiggle ====

mod_name = "m1A" # change this name according to the modification you want to analyze. This is used to create the folder and the name of the files
probe_names = [mod_name]
values = np.arange(2, len(probe_names) + 2, 1)
mod_dictionary = {probe_names[i]: values[i] for i in range(len(probe_names))}

# === Segmentation (or chuncks) variables ========
# these are the same variable used in ModiTraC.

variables_segmentation = (16, # how many variation of the signal per file
                            40, # sequence length to analyze
                            600, # maximum length of the signal to analyze
                            int(600/16) # shift. usually it is maximum length divided by the number of variation of the signal per file
                            )

# === select the unmodified and modified position in the construct and their status. it is in 0-count ===

"""
====================================================

This two varialbes are used to select the position that you want to track in the construct:

1) positions: list of integers. positions that you want that the software will track. it is in 0-count. for example, 
if you have a construct with 100 bases and you want to track the position 74 and 105, you have to put [73,104].
These positions can be modified or unmodifed ones. You will decide if they are modified or not in the next variable.

2) positions_status: list of boolean. it tells if the positions selected are modified or not. For example, if you have a construct with 100 bases 
and you want to track the position 73 and 104, and the position 73 is unmodified and the position 104 is modified, you have to put [False, True].

If you want to use IVT data, and use full reads, create one position and position status.
After it, change take_region_arond_mod = False.
====================================================
"""

positions = [73,104]
positions_status = [False, True] 
take_region_arond_mod = True # if you want to take the region around the modification, put True. if you want to take the full read, put False.

# === Select how many reads to resquiggle and to cut ====

Indexes = (0,
            100000)

# === varialbe to decide if betta table is used or not. if you used betta, put True.

betta_table_used = True

for name_folder in main_folder_list:

    if betta_table_used == True:

        betta_tables_path = main_folder + "/" + name_folder +  "/simplex_randomer_calls"
        tsv_table_flie = glob.glob(betta_tables_path + "/*.tsv") # this generates a list of files

        split_names = tsv_table_flie[0].split("/")
        Current_header = split_names[-1][:-9] # take the name of the tables

        # Load the betta table
        table = pd.read_csv(tsv_table_flie[0], sep="\t")

        # Filter rows where 'gap_seq_match' is True
        betta_table = table[table["gap_seq_match"] == True]

        # Select only 'read_id' and 'called_gap_seq' columns
        betta_table = betta_table[["read_id", "called_gap_seq"]]

    else:
        Betta_table = pd.DataFrame() # create an empty dataframe if you don't have betta table

    # select the bam-path

    bam_aligned = glob.glob(main_folder + "/" + name_folder + "/*ref.bam") # this generates a list of files
    bam_file = bam_aligned[0]

    for i in range(len(positions)): # right now, it is range 2 because i have only 2 positions in each oligos

        mod_status = positions_status[i] # check if the position is modified or not

        if mod_status == True: # if the position is modified, it will be the first one to analyze

            Variables = ("mod_mapping", #.text()
                            True, # Data are modified? 
                            take_region_arond_mod, # Take only region around modification?  
                            "m1A_rnd_mod_", 
                            mod_name,
                            positions[i], # position value. check the resquiggle function to understand if has to be 0 or 1 indexing (check "mod_pos" variable)
                            0,
                            positions, #position to track, but from zero indexing
                            positions_status) # check status if the position is modified or not             

            #this creates several folder and save inside the data
            Directory = Current_header + "_" + name_folder + "_set_modified"
            Final_path = os.path.join(save_path, Directory) 
            os.makedirs(Final_path, exist_ok=True)

        else:

            Variables = ("mod_mapping", #.text()
                            False, # Data are modified?
                            take_region_arond_mod, # Take only region around modification? 
                            "m1A_rnd_unmod_", 
                            mod_name,
                            positions[i], 
                            0,
                            positions, #position to track, but from zero indexing
                            positions_status) # check status if the position is modified or not              

            #this creates several folder and save inside the data
            Directory = Current_header + "_" + name_folder + "_set_unmodified"
            Final_path = os.path.join(save_path, Directory) 
            os.makedirs(Final_path, exist_ok=True)

        Remora_resquigle_Generation_data_randomer(pod5_path, 
                                                bam_file, 
                                                level_table_file, 
                                                Final_path, 
                                                Variables, 
                                                variables_segmentation, 
                                                Indexes, 
                                                mod_dictionary, 
                                                betta_table, 
                                                i,
                                                betta_table_used)

