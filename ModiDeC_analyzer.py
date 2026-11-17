#%%

import pandas as pd
import numpy as np
import os
from scipy.stats import ttest_ind, fisher_exact
from statsmodels.stats.multitest import multipletests
from joblib import Parallel, delayed
import gffutils
from tqdm import tqdm
from Utils_analyzer import *
from matplotlib_venn import  venn2, venn3
import matplotlib.pyplot as plt
import statsmodels.api as sm
import bioframe as bf

"""
Variables that can be extracted after ModiDeC analysis:

    - chr_names = list of all the chomosome names

    - chr_dfs = it is a dictionary where keys or flag are the chromosome.
                inside each flag, you can find a pandas dataframe (df) that
                contains all the siginificant detected RNA modification 
                positions for each sample.
                         
ModiDeCAnalyzer was created to do meta-data analysis after ModiDeC analyzes a sample.
With this software, it is possible to maybe point position or regions where the modifications
have biological meaning.                            
"""

class ModiDeCAnalyzer:

    def __init__(self):

        # Chromosome processing
        self.chr_names = [f'chr{i}' for i in range(1, 23)]
        self.chr_names.append("chrX")
        self.chr_names.append("chrY")
        self.chr_names.append("chrM")

        self.delta_freq_threshold = 3.0
        # |distance| cutoff — replaces delta_freq as the significance criterion
        self.distance_threshold = 2.0
        # floor for a zero control baseline (mod_frequency lives in [0, 1]),
        # so 0 -> something yields a very high distance instead of dividing by zero
        self.min_frequency = 0.03

    # ==============================
    # Convert the transcrit analysis to genome analysis
    # =============================

    def Transcript_to_genome_convertion(self, data_folder, save_folder,  df_file):

        data_list = os.listdir(data_folder)

        db = gffutils.FeatureDB(df_file) # load annotation to link transcripts to genome.

        Directory_data_name = "ModiDeC_genome_conversion"
        Directory_path = os.path.join(save_folder, Directory_data_name) 
        os.makedirs(Directory_path , exist_ok=True)

        for i in range(len(data_list)):

            tsv_file = data_list[i]

            df = pd.read_csv(data_folder + "/" + tsv_file, sep ="\t")

            chroms, positions, strands = [], [], []

            for _, row in tqdm(df.iterrows(), total=len(df)):

                full_transcript  = row["transcript"]
                transcript_id = full_transcript.split("|")[0]
                pos = row["position_1"]  # or choose position_0

                chrom, genomic_pos, strand = transcript_to_genomic(db, transcript_id, pos)
                chroms.append(chrom)
                positions.append(genomic_pos)
                strands.append(strand)            

            df["chrm"] = chroms
            df["position"] = positions
            df["strand"] = strands

            summary = (
                df.dropna(subset=["chrm", "position"])
                .groupby(["chrm", "position", "strand"])
                .agg(
                    mod_frequency_mean =("mod_frequency", "mean"),
                    Pseudo_coverage = ("coverage", "mean"),
                )
                .reset_index()
            )

            summary = summary[summary["Pseudo_coverage"] >= 2]

            summary.to_csv(Directory_path + "/" + tsv_file, sep="\t", index=False)

    # ==================================
    # Function to preprocess the data and collect, 
    # per each chromosome, all the samples analysis 
    # ==================================
    
    def Preprocess_Data(self, data_folder):

        # Folder with your files
        data_list = os.listdir(data_folder)

        # Read all files
        all_dataframes = [pd.read_csv(data_folder + "/" + fp, delimiter="\t") for fp in data_list]

        self.chr_dfs = {}

        for chr in self.chr_names:
            chr_parts = []

            for idx, df_Data in enumerate(all_dataframes):
                # Apply filters: coverage and modification frequency
                Filtered_data = df_Data[
                    (df_Data["chrm"] == chr) 
                ]

                colname = data_list[idx][:-4]

                if Filtered_data.empty:
                    # Create empty frame with correct schema
                    mod_freq_series = pd.DataFrame(columns=["position", colname])
                else:
                    mod_freq_series = pd.DataFrame({
                        "position": Filtered_data["position"],
                        colname: zip(Filtered_data["mod_frequency_mean"], Filtered_data["Pseudo_coverage"])
                    })

                chr_parts.append(mod_freq_series)

            # Merge all sample DataFrames on 'position' to avoid duplicate columns
            if chr_parts:
                merged_chr_df = chr_parts[0]
                for df in chr_parts[1:]:
                    merged_chr_df = pd.merge(merged_chr_df, df, on='position', how='outer')

                # Fill missing positions with (0, 0): freq=0 (unmodified), cov=0
                sample_cols = [c for c in merged_chr_df.columns if c != "position"]
                merged_chr_df[sample_cols] = merged_chr_df[sample_cols].applymap(
                    lambda x: (0, 0) if pd.isna(x) else x
                )

                merged_chr_df = merged_chr_df.sort_values('position').reset_index(drop=True)
            else:
                merged_chr_df = pd.DataFrame(columns=['position'])

            self.chr_dfs[chr] = merged_chr_df

    #===== generate a Venn profile ====
    # Important... It can only analyze 2 or 3 datasets at ones.
    # ==================================

    def plot_Venn(self, data_path):
       
        data_list = os.listdir(data_path)

        # Read each BED file and convert to a set of start positions
        bed_sets = []

        for f in data_list:

            file_path = os.path.join(data_path, f)
            bed_df = pd.read_csv(file_path, sep="\t")

            #combine chromosome and position
            positions = set(zip(bed_df["chrm"], bed_df["position"]))
            bed_sets.append(positions)

        # Generate Venn diagram
        plt.figure(figsize=(6,6))
        
        if len(bed_sets) == 2:
            venn2(bed_sets, set_labels=[os.path.splitext(f)[0] for f in data_list])
        
        elif len(bed_sets) == 3:
            venn3(bed_sets, set_labels=[os.path.splitext(f)[0] for f in data_list])

        plt.title("Venn Diagram")
        plt.show() 

    #===== differential modification "expression" for control Vs condition ====
    # After selecting the model (ttest,fisher, logistic), it analyze possible
    # relevenat sites that have biological meaning in the conditions.
    # It is similar di differential gene expression, but for modified RNA positions.
    # ==================================

    def Diff_modification_analysis(self, Ctr_vs_cond, model, abs_error = 0.1):

        # === read the control condition tsv file and split control and condition ====
        Ctr_vs_cond = pd.read_csv(Ctr_vs_cond, sep ="\t")
        Controls = Ctr_vs_cond[Ctr_vs_cond["ctrl_Vs_Condtion"] == 0]["Samples_name"]
        Conditions = Ctr_vs_cond[Ctr_vs_cond["ctrl_Vs_Condtion"] == 1]["Samples_name"]

        # === store the differential expression
        self.chr_diff_mod = {}

        for i in range(len(self.chr_names)):

            chr_single_df = self.chr_dfs[self.chr_names[i]]

            # check if a chrosome is empty, if it is empty, then skip the analysis for that chromosome
            if chr_single_df.empty:
                self.chr_diff_mod[self.chr_names[i]] = pd.DataFrame()
                continue

            # Filter positions with data in both groups
            chr_single_df = chr_single_df[
                chr_single_df[Controls.tolist() + Conditions.tolist()]
                .notna()
                .sum(axis=1) > 0
            ]

            df_chr_ctrl = chr_single_df[Controls]
            df_chr_cond = chr_single_df[Conditions]

            # === here i have to reconstruct frequency and coverage from the toupple ===

            ctrl_freq_mat = np.array([[t[0] for t in row] for row in df_chr_ctrl.to_numpy()], dtype=float)
            ctrl_cov_mat = np.array([[t[1] for t in row] for row in df_chr_ctrl.to_numpy()], dtype=float)

            cond_freq_mat = np.array([[t[0] for t in row] for row in df_chr_cond.to_numpy()], dtype=float)
            cond_cov_mat = np.array([[t[1] for t in row] for row in df_chr_cond.to_numpy()], dtype=float)

            # Replace zero frequencies with a small value to count noise and treshold
            ctrl_freq_mat = np.where(ctrl_freq_mat == 0, self.min_frequency, ctrl_freq_mat)
            cond_freq_mat = np.where(cond_freq_mat == 0, self.min_frequency, cond_freq_mat)

            # === calculate additional meta-data for statistical analysis ===

            ctrl_mean = ctrl_freq_mat.mean(axis=1)
            cond_mean = cond_freq_mat.mean(axis=1)
            delta     = (cond_mean - ctrl_mean) * 100           # matches your original *100 in delta_freq
            
            # meaningful frequency so the position keeps a very high distance.
            distance = (cond_mean - ctrl_mean) / (1.25* abs_error * ctrl_mean) # 1.25 is used to convert MAPE to standard deviation, assuming a normal distribution of errors.

            pseudocount = 1e-6
            log2fc    = np.log2((cond_mean + pseudocount) / (ctrl_mean + pseudocount))
            positions = chr_single_df["position"].to_numpy()

            if model == "ttest":

                stat_arr, pval_arr = ttest_ind(ctrl_freq_mat, cond_freq_mat, axis=1, equal_var=False)

            elif model == "fisher":

                ctrl_mod, ctrl_non, cond_mod, cond_non, _, _ = build_contingency_matrices(ctrl_freq_mat, ctrl_cov_mat, cond_freq_mat, cond_cov_mat)

                total_ctrl_mod = ctrl_mod.sum(axis=1)
                total_ctrl_non = ctrl_non.sum(axis=1)
                total_cond_mod = cond_mod.sum(axis=1)
                total_cond_non = cond_non.sum(axis=1)

                n_sites   = len(positions)
                keep_mask = (total_ctrl_mod + total_ctrl_non) > 0
                idx_kept  = np.where(keep_mask)[0]

                tables = np.stack([
                    total_ctrl_mod[idx_kept], total_ctrl_non[idx_kept],
                    total_cond_mod[idx_kept], total_cond_non[idx_kept],
                ], axis=1)

                out = Parallel(n_jobs= 4, prefer="processes")(
                    delayed(fisher_site)(row) for row in tables
                )

                stat_arr = np.full(n_sites, np.nan)
                pval_arr = np.full(n_sites, np.nan)
                if out:
                    stat_arr[idx_kept] = [s for s, _ in out]
                    pval_arr[idx_kept] = [p for _, p in out]

            elif model == "logistic":

                ctrl_mod, _, cond_mod, _, ctrl_cov_safe, cond_cov_safe = build_contingency_matrices(ctrl_freq_mat, ctrl_cov_mat, cond_freq_mat, cond_cov_mat)

                n_sites = len(positions)
                n_ctrl  = ctrl_freq_mat.shape[1]
                n_cond  = cond_freq_mat.shape[1]
                condition = np.concatenate([np.zeros(n_ctrl), np.ones(n_cond)])
                X = sm.add_constant(condition)

                keep_mask = (ctrl_cov_safe.sum(axis=1) > 0) & (cond_cov_safe.sum(axis=1) > 0)
                idx_kept  = np.where(keep_mask)[0]

                glm_args = []
                for idx in idx_kept:
                    y = np.concatenate([
                        ctrl_mod[idx] / np.maximum(ctrl_cov_safe[idx], 1),
                        cond_mod[idx] / np.maximum(cond_cov_safe[idx], 1),
                    ])
                    trials = np.concatenate([ctrl_cov_safe[idx], cond_cov_safe[idx]])
                    glm_args.append((y, X, trials))

                out = Parallel(n_jobs = 4, prefer="processes")(
                    delayed(one_glm)(y, X, trials) for y, X, trials in glm_args
                )

                stat_arr = np.full(n_sites, np.nan)
                pval_arr = np.full(n_sites, np.nan)
                if out:
                    stat_arr[idx_kept] = [s for s, _ in out]
                    pval_arr[idx_kept] = [p for _, p in out]


            results_df = pd.DataFrame({
                "position":  positions,
                "delta_freq": delta,
                "distance": distance,
                "log2FC":    log2fc,
                "statistic": stat_arr,
                "p_val":     pval_arr,
                "neg_log_p": -np.log10(pval_arr),
            })

            # Benjamini-Hochberg FDR — per-chromosome, only on valid p-values
            if not results_df.empty:
                valid_mask = results_df["p_val"].notna()
                p_adj = np.full(len(results_df), np.nan)
                if valid_mask.any():
                    p_valid = results_df.loc[valid_mask, "p_val"].values
                    _, p_corrected, _, _ = multipletests(p_valid, alpha=0.05, method="fdr_tsbh")
                    p_adj[valid_mask.values] = p_corrected
                results_df["p_adj"] = p_adj
                results_df["neg_log_p_adj"] = -np.log10(np.clip(p_adj, 1e-100, 1.0))
            else:
                results_df["p_adj"]         = np.array([], dtype=float)
                results_df["neg_log_p_adj"] = np.array([], dtype=float)

            self.chr_diff_mod[self.chr_names[i]] = results_df


    #===== Filter only significant posiotion  ====
    # After the diff. modification analysis, extract the relevant positions.
    # ==================================

    def Extract_significant_positions(self, p_var):

        self.chr_diff_mod_filtered = {}
        self.chr_diffmod_bed = {}

        # extracting significant positions from the diff. mod. expr. analysis
        # this first part will keep the statistics of the analysis

        for chr in self.chr_names:

            # select a chromosome
            chr_single_df = self.chr_diff_mod[chr]

            bed_rows = []

            try:
                # i did the change to the code to make it flexible with p_adj or for p_val
                # significance now comes from |distance| >= 2, not from delta_freq

                filtered_df = chr_single_df[
                    (chr_single_df[p_var] < 0.05) &
                    (chr_single_df['distance'].abs() >= self.distance_threshold )
                ]
                self.chr_diff_mod_filtered[chr] = filtered_df

                for _, row in filtered_df.iterrows():

                    pos = int(row['position'])
                    P_val = row[p_var]
                    delta_freq = row['delta_freq']
                    distance = row['distance']
                    # BED format uses 0-based start, and usually 1-bp wide regions if not otherwise specified
                    chrom_start = pos
                    chrom_end = pos + 1
                    bed_rows.append([
                        chr,
                        chrom_start,
                        chrom_end,
                        P_val,
                        delta_freq,
                        distance])

            except:
                None

            # Create BED DataFrame
            bed_df = pd.DataFrame(bed_rows, columns=['chrom', 'start', 'end', p_var, 'delta_frequency', 'distance'])
            self.chr_diffmod_bed[chr] = bed_df


    #===== Significant gene extraction  ====
    # It extract the genes names where biological relevant positions (after the diff. modificantion analysis)
    # where detected. this is important for gene onthology.
    # ==================================

    def Extract_significant_genes(self, gtf_file, genes_only=True):

        self.relevant_genes = {}
        self.Bio_frame_analysis = {}

        # Load GTF to pandas
        gtf_df = pd.read_csv(
            gtf_file, sep='\t', comment='#',
            header=None,
            names=['chrom','source','feature','start','end','score','strand','frame','attributes']
        )

        if genes_only:
            gtf_df = gtf_df[gtf_df['feature'] == 'gene']

        for probe in self.chr_names:

            bed_df = self.chr_diffmod_bed[probe].copy()

            # If bed_df is empty, skip
            if bed_df.empty:
                self.Bio_frame_analysis[probe] = pd.DataFrame()
                continue

            # Use bioframe overlap to find intersecting intervals
            overlaps = bf.overlap(bed_df, gtf_df, how='inner',
                                suffixes=('_pos','_gtf'))

            # If overlaps is empty, just store empty DataFrame
            if overlaps.empty:
                self.Bio_frame_analysis[probe] = pd.DataFrame()
                continue

            overlaps['gene_name'] = overlaps['attributes_gtf'].apply(get_gene_name)

            self.Bio_frame_analysis[probe] = overlaps

        for probe in self.chr_names:

            bio_frame_chr = self.Bio_frame_analysis[probe]

            # If bed_df is empty, skip
            if bio_frame_chr.empty:
                self.relevant_genes[probe] = pd.DataFrame()
                continue

            unique_pos_per_gene = bio_frame_chr.drop_duplicates(subset=["start_pos", "gene_name"])
            Counts_genes = unique_pos_per_gene["gene_name"].value_counts()
            Counts_genes_df = Counts_genes.reset_index()
            Counts_genes_df.columns = ['gene_name', 'count']

            self.relevant_genes[probe] = Counts_genes_df


    #===== Extract Transcript from significant genes  ====
    # Track back the transripts that are linked to relevant genes and positions
    # detected during the analysis.
    # ==================================

    def get_transcripts_for_genes(self, chr, gtf_file, N_top):
       
        # Load GTF
        gtf = pd.read_csv(
            gtf_file,
            sep="\t",
            comment="#",
            header=None,
            names=["chrom","source","feature","start","end",
                "score","strand","frame","attributes"],
            dtype=str
        )

        # Keep only transcript rows
        gtf = gtf[gtf["feature"] == "transcript"]

        # Extract gene_name
        gtf["gene_name"] = gtf["attributes"].str.extract(r'gene_name "([^"]+)"')

        # Extract transcript_id
        gtf["transcript_id"] = gtf["attributes"].str.extract(r'transcript_id "([^"]+)"')

        single_df = self.relevant_genes[chr]

        # check if the dataframe is empty
        if single_df.empty:
            self.Relevant_chr_transcripts = pd.DataFrame()

        else:

            # Select top N genes
            top_genes_df = single_df.nlargest(N_top, 'count')
            gene_list = top_genes_df["gene_name"].tolist()

            # Filter to your genes
            filtered = gtf[gtf["gene_name"].isin(gene_list)]

            self.Relevant_chr_transcripts = filtered["transcript_id"].dropna().unique()


    #===== Load per-sample transcript data (shared helper) ====
    # Loads TSV files from data_folder, filters by transcript_id,
    # splits into control / condition groups using the ctrl_vs_cond TSV.
    # Returns (ctrl_frames, cond_frames, ctrl_cov_frames, cond_cov_frames) — lists of DataFrames indexed by position_0.
    # ==================================

    def _load_transcript_sample_data(self, data_folder, tsv_path, transcript_id):

        ctr_vs_cond = pd.read_csv(tsv_path, sep="\t")
        ctrl_samples = ctr_vs_cond[ctr_vs_cond["ctrl_Vs_Condtion"] == 0]["Samples_name"].tolist()
        cond_samples = ctr_vs_cond[ctr_vs_cond["ctrl_Vs_Condtion"] == 1]["Samples_name"].tolist()

        ctrl_frames = []
        cond_frames = []
        ctrl_cov_frames = []
        cond_cov_frames = []

        for fname in os.listdir(data_folder):
            if not fname.endswith(".tsv"):
                continue
            sample_name = fname[:-4]
            fpath = os.path.join(data_folder, fname)
            df = pd.read_csv(fpath, sep="\t")
            df = df[df["transcript"].str.split("|").str[0] == transcript_id][["position_0", "mod_frequency","coverage"]].copy()

            if df.empty:
                continue
            # Guard against duplicate position_0 rows (e.g. from appended pipeline reruns).
            df = df.groupby("position_0", as_index=False).agg({"mod_frequency": "mean", "coverage": "mean"})                       
            freq_df = df[["position_0", "mod_frequency"]].rename(columns={"mod_frequency": sample_name})
            cov_df = df[["position_0", "coverage"]].rename(columns={"coverage": sample_name})

            if sample_name in ctrl_samples:
                ctrl_frames.append(freq_df.set_index("position_0"))
                ctrl_cov_frames.append(cov_df.set_index("position_0"))
            elif sample_name in cond_samples:
                cond_frames.append(freq_df.set_index("position_0"))
                cond_cov_frames.append(cov_df.set_index("position_0"))

        return ctrl_frames, cond_frames, ctrl_cov_frames, cond_cov_frames


    #===== Build transcript data (average mod frequency per group) ====
    # For a given transcript, compute the average modification frequency
    # per position for control and condition groups.
    # Returns (ctrl_df, cond_df) each with columns: position_0, average_mod_frequency
    # ==================================

    def Build_transcript_data(self, data_folder, tsv_path, transcript_id):

        ctrl_frames, cond_frames, _, _ = self._load_transcript_sample_data(
            data_folder, tsv_path, transcript_id
        )

        def _average(frames):
            if not frames:
                return pd.DataFrame(columns=["position_0", "average_mod_frequency"])
            merged = pd.concat(frames, axis=1).fillna(0.0)
            avg = merged.mean(axis=1).reset_index()
            avg.columns = ["position_0", "average_mod_frequency"]
            return avg.sort_values("position_0")

        self.transcript_build_data = (_average(ctrl_frames), _average(cond_frames))
        return self.transcript_build_data


    #===== Fisher exact test at transcript level ====
    # For each transcript position, run a Fisher exact test comparing
    # control vs condition modification frequencies.
    # Each sample's mod_frequency is converted to read counts using real coverage:
    #     modified   = round(freq * coverage)
    #     unmodified = coverage - modified
    # Counts are summed across samples per group to build a 2x2 table.
    # Returns DataFrame with: position_0, delta_freq, distance, p_val, significant
    # ==================================

    def Transcript_fisher_test(self, data_folder, tsv_path, transcript_id, p_var):

        ctrl_frames, cond_frames, ctrl_cov_frames, cond_cov_frames = self._load_transcript_sample_data(
            data_folder, tsv_path, transcript_id
        )

        if not ctrl_frames or not cond_frames:
            self.transcript_fisher_results = pd.DataFrame(
                columns=["position_0", "delta_freq", "distance", "p_val", "significant", "p_adj", "neg_log_p_adj"]
            )
            return self.transcript_fisher_results

        ctrl_merged = pd.concat(ctrl_frames, axis=1)
        cond_merged = pd.concat(cond_frames, axis=1)
        ctrl_cov_merged = pd.concat(ctrl_cov_frames, axis=1)
        cond_cov_merged = pd.concat(cond_cov_frames, axis=1)

        # Replace zero frequencies with a small value to count noise and threshold
        ctrl_freqs = np.where(ctrl_freqs == 0, self.min_frequency, ctrl_freqs)
        cond_freqs = np.where(cond_freqs == 0, self.min_frequency, cond_freqs)

        all_positions = sorted(set(ctrl_merged.index) | set(cond_merged.index))
        PSEUDO_COV = 1.0

        results = []
        for pos in all_positions:
            ctrl_freqs = ctrl_merged.loc[pos].values.flatten() if pos in ctrl_merged.index else np.zeros(ctrl_merged.shape[1])
            cond_freqs = cond_merged.loc[pos].values.flatten() if pos in cond_merged.index else np.zeros(cond_merged.shape[1])
            ctrl_covs = ctrl_cov_merged.loc[pos].values.flatten() if pos in ctrl_cov_merged.index else np.full(ctrl_cov_merged.shape[1], PSEUDO_COV)
            cond_covs = cond_cov_merged.loc[pos].values.flatten() if pos in cond_cov_merged.index else np.full(cond_cov_merged.shape[1], PSEUDO_COV)

            ctrl_freqs = np.nan_to_num(ctrl_freqs, nan=0.0)
            cond_freqs = np.nan_to_num(cond_freqs, nan=0.0)
            ctrl_covs = np.where(np.isnan(ctrl_covs), PSEUDO_COV, ctrl_covs)
            cond_covs = np.where(np.isnan(cond_covs), PSEUDO_COV, cond_covs)

            ctrl_mod   = int(np.round(np.sum(ctrl_freqs * ctrl_covs)))
            ctrl_unmod = int(np.round(np.sum(ctrl_covs))) - ctrl_mod
            cond_mod   = int(np.round(np.sum(cond_freqs * cond_covs)))
            cond_unmod = int(np.round(np.sum(cond_covs))) - cond_mod

            ctrl_unmod = max(ctrl_unmod, 0)
            cond_unmod = max(cond_unmod, 0)

            table = [[ctrl_mod, ctrl_unmod],
                     [cond_mod, cond_unmod]]

            try:
                _, p_val = fisher_exact(table)
            except Exception:
                p_val = 1.0

            # Delta freq in percentage (condition - control)
            ctrl_avg = np.mean(ctrl_freqs)
            cond_avg = np.mean(cond_freqs)
            delta = (cond_avg - ctrl_avg) * 100

            # same definition as the genome-level distance in Diff_modification_analysis.
            # A zero control baseline is floored at the minimum meaningful frequency,
            # giving a very high distance rather than dropping the position.
            # Frequency units (0-1), not the *100 percentage used by delta_freq.
            distance = (cond_avg - ctrl_avg) / (1.25*0.1 * ctrl_avg) # 1.25 is used to convert MAPE to standard deviation, assuming a normal distribution of errors.

            results.append({
                "position_0": pos,
                "delta_freq": delta,
                "distance": distance,
                "p_val": p_val,
            })

        self.transcript_fisher_results = pd.DataFrame(results)

        # Multiple-testing correction across all transcript positions.
        # Same method as Diff_modification_analysis (two-stage BH). Adds p_adj + neg_log_p_adj.
        if not self.transcript_fisher_results.empty:
            valid_mask = self.transcript_fisher_results["p_val"].notna()
            p_adj = np.full(len(self.transcript_fisher_results), np.nan)
            if valid_mask.any():
                p_valid = self.transcript_fisher_results.loc[valid_mask, "p_val"].values
                _, p_corrected, _, _ = multipletests(p_valid, alpha=0.05, method="fdr_tsbh")
                p_adj[valid_mask.values] = p_corrected
            self.transcript_fisher_results["p_adj"] = p_adj
            self.transcript_fisher_results["neg_log_p_adj"] = -np.log10(np.clip(p_adj, 1e-100, 1.0))
        else:
            self.transcript_fisher_results["p_adj"]         = np.array([], dtype=float)
            self.transcript_fisher_results["neg_log_p_adj"] = np.array([], dtype=float)

        # i did the change to the code to make it flexible with p_adj or for p_val
        # significance now comes from |distance| >= 2, not from delta_freq
        significant = (self.transcript_fisher_results[p_var] < 0.05) & (np.abs(self.transcript_fisher_results["distance"]) >= self.distance_threshold)
        self.transcript_fisher_results["significant"] = significant

        return self.transcript_fisher_results
# %%
