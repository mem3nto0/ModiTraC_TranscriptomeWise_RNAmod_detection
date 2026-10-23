import pod5
from remora import io , refine_signal_map, util
import os
import numpy as np
from Utils import Replace_randomer_seq, Extract_segment_signal_info


def Remora_resquigle_Generation_data_randomer(data_path, 
                                              bam_file, 
                                              level_table_file, 
                                              save_path, 
                                              Variables, 
                                              variables_segmentation, 
                                              Indexes, 
                                              mod_dictionary, 
                                              betta_table, 
                                              ind_loop,
                                              Randomer_data):
    #initial variable
    type_analysis = Variables[0]
    modified_data = Variables[1]
    take_mod_region = Variables[2]
    name_save_file = Variables[3]
    Modfied_base = Variables[4]
    mod_pos_initial = Variables[5]
    start_base_resquigle = Variables[6]

    # global variable to ensure correct insertions of modifications

    Global_mod_positions = Variables[7]
    Global_check_mod_base = Variables[8]


    #second variable for chunk size creations
    batch_size = variables_segmentation[0]
    max_label_length = variables_segmentation[1]
    time_segment = variables_segmentation[2]
    shift = variables_segmentation[3]

    # /////// read the files //////

    pod5_dr = pod5.DatasetReader(data_path)
    bam_fh = io.ReadIndexedBam(bam_file)

    # /////// take the name of reads////
    # /// read_id now are taken from the table filtered list from betta ///

    if Randomer_data == True:

        read_id = betta_table["read_id"]
        read_id =list(read_id)

        Gap_seq = betta_table["called_gap_seq"]
        Gap_seq =list(Gap_seq)

    else:

        read_id = bam_fh.read_ids   

    # read_id = bam_fh.read_ids

    # /// define the function for resquile from Remora ///
    # // old version used for DNA. maybe DNA data has to be analysed again //

    sig_map_refiner = refine_signal_map.SigMapRefiner(
                        kmer_model_filename=level_table_file,
                        do_rough_rescale=True,
                        scale_iters=0,
                        do_fix_guage=True)
    
    if type_analysis == "mod_mapping":

        labels = len(mod_dictionary)

    if type_analysis == "basecalling":

        labels = 4

    start_Index = Indexes[0]

    for name_id in read_id[Indexes[0]: Indexes[1]]: #need to find a way to choose the ids.

        start_Index += 1
        print(start_Index)
        seq_resquigle = ""
        position_adjusting = 0
        Error_read = False

        try:

            # /// extract the select read and info from bam file ///

            pod5_read = pod5_dr.get_read(name_id)
            bam_read = bam_fh.get_first_alignment(name_id)

            # /// after extraction, obtain the basecalling information ///

            if bam_read.is_reverse: #correct the signal for forward direction
                flip = False
            else:
                flip = True

            #/// read data
            read_analysed = io.Read.from_pod5_and_alignment(pod5_read, bam_read, reverse_signal = flip)

            probe_new_ref = read_analysed.ref_seq

            if Randomer_data == True:

                #search the betta sequence value
                adjusted_randomer_seq = Gap_seq[start_Index - 1]
                probe_new_ref = Replace_randomer_seq(probe_new_ref, adjusted_randomer_seq) 
            
            probe_new_ref = probe_new_ref.replace("U", "T")
            read_analysed.ref_seq = probe_new_ref

            # // resquigle the data with the refence
            read_analysed.set_refine_signal_mapping(sig_map_refiner, ref_mapping=True)

            start_of_mapping = read_analysed.extract_ref_reg(
                read_analysed.ref_reg.adjust(start_adjust = 0, end_adjust=read_analysed.ref_reg.len))

            Raw_signal = start_of_mapping.norm_signal
            seq_resquigle = start_of_mapping.seq
            start_end_resquigle = start_of_mapping.seq_to_sig_map

            # /// check if the modification position has to be adjusted ///
            position_adjusting =start_of_mapping.ref_reg.start
        
        except:

            print("error")
            position_adjusting = 0
            seq_resquigle = ""
            Error_read = True  
                    
        val_total_seq = position_adjusting + len(seq_resquigle)
        high_threshold = mod_pos_initial + 10 #int(max_label_length/2)
        
        # // select only high score quality, extrapolate signal and save data //

        start_analysis = False

        if take_mod_region == True:

            if high_threshold < val_total_seq and position_adjusting < mod_pos_initial and Error_read == False: 

                start_analysis = True

        else:

            if  Error_read == False:

                    start_analysis = True


        if  start_analysis == True: 

            Signal_onehot = np.zeros([len(Raw_signal),4 + 1]) # this is the second input, with same shape as the raw signal. this approach help the data generation
            Output_onehot = np.zeros([len(Raw_signal), labels + 2]) # Output of the neural netwrok as the same shape of the raw signal. this approach help the data generation

            mod_pos = mod_pos_initial - position_adjusting            
            seq_resquigle_mod = seq_resquigle

            for kk in range(len(Global_mod_positions)): # testing new resquigle sequence assignment

                global_mod_status = Global_check_mod_base[kk]

                if global_mod_status == True:

                    global_mod_position = Global_mod_positions[kk]  - position_adjusting 
                    seq_resquigle_mod = seq_resquigle_mod[:global_mod_position] + "X" + seq_resquigle_mod[global_mod_position +1:] 


                global_mod_position = 0
                global_mod_status = []
            
            

            if type_analysis == "mod_mapping":
                
                #modification_dict = {"G":2, "M":3, "I":4, "P":5}
                value_modification = int(mod_dictionary[Modfied_base])
                base_dict_output = { "A":1, "C":1, "G":1, "T":1,"X":value_modification} # variable

            if type_analysis == "basecalling":

                base_dict_output = { "A":1, "C":2, "G":3, "T":4, "X":5}
                
            base_dict = {"A":1, "C":2, "G":3, "T":4}

            try:

                for k in range(len(seq_resquigle)):

                    start_resq = start_end_resquigle[k] # indec where an event was detected
                    Signal_onehot[start_resq,base_dict[seq_resquigle[k]]] = 1
                    Output_onehot[start_resq,base_dict_output[seq_resquigle_mod[k]]] = 1

                    # collect the signal info into the matrix signal info

                if type_analysis == "mod_mapping" and modified_data == True:

                    mod_position = np.where(Output_onehot[:,value_modification] > 0)[0][0]

                if type_analysis == "mod_mapping" and modified_data == False:

                    if take_mod_region == True:

                        mod_position = np.where(Output_onehot[:,1] > 0)[0][mod_pos]

                    else:
                        
                        mod_position = 0
                        
                if type_analysis == "basecalling" and modified_data == True:

                    mod_position = np.where(Output_onehot[:,5] > 0)[0][0]

                if type_analysis == "basecalling" and modified_data == False: # to check for the others

                    if take_mod_region == True:

                        mod_position = np.where(Output_onehot[:,1] > 0)[0][mod_pos]

                    else:
                        
                        mod_position = 0

                if take_mod_region == True:

                    minus_start = np.abs(start_end_resquigle[mod_pos - start_base_resquigle] - mod_position)

                    N_shift = int((time_segment + minus_start)/shift)

                else:

                    N_shift = int((len(Raw_signal) - time_segment)/shift)


                for n in range(int(N_shift/batch_size)):

                    train1_batch = np.zeros([batch_size, time_segment]) # input that contains raw signal
                    train2_batch = np.zeros([batch_size, max_label_length, 4]) # input that contains sequence informations
                    train3_batch = np.zeros([batch_size, max_label_length, 3]) # input that contains signal information
                    output_batch = np.zeros([batch_size, max_label_length, 1 + labels])

                    for m in range(batch_size):

                        if take_mod_region == True:
                            
                            midlle_mod_position = mod_position #+ int(0.5*np.abs(start_end_resquigle[mod_pos + 1] - start_end_resquigle[mod_pos]))
                            start = midlle_mod_position - n*batch_size*shift - m*shift
                            end = start + time_segment

                        else:

                            start = n*batch_size*shift + m*shift
                            end = start + time_segment

                        output_for_batch = np.zeros([max_label_length,1 + labels])
                        train2_for_batch = np.zeros([max_label_length,4])
                        train3_for_batch = np.zeros([max_label_length,3])

                        # // here I am using a trick. All the bases has no zero value
                        # making again the one-hot into an array and removing the 0 values,
                        # I obtain the index of the final one-hot sequence for train2 and output

                        probe_1 = np.argmax(Signal_onehot[start:end,:], axis = -1)
                        probe_1 = probe_1[probe_1 != 0]
                        probe_1 = probe_1 - 1

                        probe_2 = np.argmax(Output_onehot[start:end,:], axis = -1)
                        probe_2 = probe_2[probe_2 != 0]
                        probe_2 = probe_2 - 1

                        signal_info = Extract_segment_signal_info(Raw_signal[start:end], Signal_onehot[start:end,:])

                        try:

                            for kk in range(len(probe_1)):
                                
                                train2_for_batch[kk, probe_1[kk]] = 1
                                output_for_batch[kk, probe_2[kk]] = 1

                            train3_for_batch[:len(probe_1),:] = signal_info

                        except:

                            for kk in range(max_label_length):
                                
                                train2_for_batch[kk, probe_1[kk]] = 1
                                output_for_batch[kk, probe_2[kk]] = 1

                            train3_for_batch[:max_label_length,:] = signal_info[:max_label_length,:]

                        # try/expect is places for data that are too short for storage
                        # the problem is only related to modified data.

                        try:

                            train1_batch[m] = Raw_signal[start:end]
                            train2_batch[m] = train2_for_batch
                            train3_batch[m] = train3_for_batch
                            output_batch[m] = output_for_batch

                        except:

                            if mod_position < int(time_segment/2):                            
                                start = mod_position
                                end = start + time_segment

                            else:     
                                start = mod_position - int(time_segment/2)
                                end = start + time_segment

                            probe_1 = np.argmax(Signal_onehot[start:end,:], axis = -1)
                            probe_1 = probe_1[probe_1 != 0]
                            probe_1 = probe_1 - 1

                            probe_2 = np.argmax(Output_onehot[start:end,:], axis = -1)
                            probe_2 = probe_2[probe_2 != 0]
                            probe_2 = probe_2 - 1

                            signal_info = Extract_segment_signal_info(Raw_signal[start:end], Signal_onehot[start:end,:])


                            try:

                                for kk in range(len(probe_1)):
                                    
                                    train2_for_batch[kk, probe_1[kk]] = 1
                                    output_for_batch[kk, probe_2[kk]] = 1

                                train3_for_batch[:len(probe_1),:] = signal_info


                            except:

                                for kk in range(max_label_length):
                                    
                                    train2_for_batch[kk, probe_1[kk]] = 1
                                    output_for_batch[kk, probe_2[kk]] = 1

                                train3_for_batch[:max_label_length,:] = signal_info[:max_label_length,:]

                            train1_batch[m] = Raw_signal[start:end]
                            train2_batch[m] = train2_for_batch
                            train3_batch[m] = train3_for_batch
                            output_batch[m] = output_for_batch

                    file_name = name_save_file + f"{int(ind_loop)}_{int(start_Index)}" + f"_{n}.npz"

                    np.savez_compressed(os.path.join(save_path,file_name), 
                                        train_input = train1_batch,
                                        train_input2 = train2_batch,
                                        train_input3 = train3_batch,
                                        train_output = output_batch)

        # // save long rads enter in the quality check. maybe is not necessary
                    
            except Exception as e:
                print(e)