import matplotlib.pyplot as plt
import re
import seaborn as sns
import numpy as np
from scipy.stats import fisher_exact, chi2
from scipy.stats import f as fdist
import statsmodels.api as sm

# =======================================
# Function to covert transcript to genome analysis
# =======================================

def transcript_to_genomic(db, transcript_id, transcript_pos):

    """Convert transcript-relative position (1-based) to genomic coordinate."""
    try:
        tx = db[transcript_id]
    except Exception:

        return None, None, None

    strand = tx.strand
    chrom = tx.chrom

    # Collect exons for this transcript
    exons = list(db.children(transcript_id, featuretype="exon", order_by="start"))
    if strand == "-":
        exons = sorted(exons, key=lambda e: e.end, reverse=True)

    # Traverse exons until we reach the transcript position
    remaining = transcript_pos
    for exon in exons:
        exon_len = exon.end - exon.start + 1
        if remaining <= exon_len:
            if strand == "+":
                genomic_pos = exon.start + remaining - 1
            else:
                genomic_pos = exon.end - remaining + 1
            return chrom, genomic_pos, strand
        else:
            remaining -= exon_len

    return None, None, None  # position beyond transcript length

# =======================================
# Function to  generate a volcano plot
# =======================================

def Generate_volcano_plots(Chr_names, Data_analyzed):

    # you have 24 subsets of your data to plot.
    # Replace this with actual subset logic if needed.
    num_rows, num_cols = 6, 4
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(20, 30))
    axes = axes.flatten()  # To easily index subplots in a 1D loop


    for i in range(num_rows * num_cols):
        ax = axes[i]
        Final_analysis_df = Data_analyzed[Chr_names[i]]

        try:
            # Create masks
            blue_mask = (Final_analysis_df['delta_freq'] <= -4) & (Final_analysis_df['p_val'] < 0.05)
            red_mask = (Final_analysis_df['delta_freq'] >= 4) & (Final_analysis_df['p_val'] < 0.05)
            gray_mask = ~(blue_mask | red_mask)

            # Plot gray points
            ax.scatter(
                Final_analysis_df.loc[gray_mask, 'delta_freq'],
                Final_analysis_df.loc[gray_mask, 'neg_log_p'],
                color='gray', alpha=0.5, label='Not significant'
            )

            # Plot blue points
            ax.scatter(
                Final_analysis_df.loc[blue_mask, 'delta_freq'],
                Final_analysis_df.loc[blue_mask, 'neg_log_p'],
                color='blue', alpha=0.8, label='Significant decrease (< -5%)'
            )

            # Annotate blue points
            for idx, row in Final_analysis_df[blue_mask].iterrows():
                ax.text(row['delta_freq'], row['neg_log_p'], str(int(row['positions'])), 
                        fontsize=6, color='blue', ha='center', va='bottom')

            # Plot red points
            ax.scatter(
                Final_analysis_df.loc[red_mask, 'delta_freq'],
                Final_analysis_df.loc[red_mask, 'neg_log_p'],
                color='red', alpha=0.8, label='Significant increase (> 5%)'
            )

            # Annotate red points
            for idx, row in Final_analysis_df[red_mask].iterrows():
                ax.text(row['delta_freq'], row['neg_log_p'], str(int(row['positions'])), 
                        fontsize=6, color='red', ha='center', va='bottom')

        except:
            None

        # Decorations
        ax.set_xlabel('Difference in methylation (%)', fontsize=10)
        ax.set_ylabel('p-value', fontsize=10)
        ax.set_title(Chr_names[i], fontsize=12)
        ax.axhline(y=1.29, color='black', linestyle='--', linewidth=1)
        ax.axvline(x=4, color='black', linestyle='--', linewidth=1)
        ax.axvline(x=-4, color='black', linestyle='--', linewidth=1)
        ax.grid(True)
        ax.set_xlim(-100, 100)
        # Optional: add legend only for the first subplot
        if i == 0:
            ax.legend(fontsize=6)

    plt.tight_layout()
    plt.show()

# ==========================
# Extract relevant gene names after analysis
# ================

def get_gene_name(attr):
    m = re.search(r'gene_name "([^"]+)"', attr)
    return m.group(1) if m else None

# ==============================
#     Plot a horizontal bar plot of the top N genes by count.
#     Parameters:
#    - counts_df: pandas DataFrame with columns 'gene_name' and 'counts'
#    - top_n: int, number of top genes to display
#    - chrm: str, selected cromosome
#    - palette: str or list, color palette for bars
# ==============================

def plot_top_genes(counts_df, chrm, top_n, palette='viridis'):
    
    Single_df = counts_df[chrm]

    # Select top N genes
    top_genes = Single_df.nlargest(top_n, 'count')

    # Plot
    plt.figure(figsize = (8,6))
    sns.barplot(x='count', y='gene_name', data=top_genes, palette=palette)
    plt.xlabel('Counts')
    plt.ylabel('Gene')
    plt.title(f'Top {top_n} Genes by Count')
    plt.tight_layout()
    plt.show()


# ==============================
#     Build a matrix for the fisher and logistic regression
# ==============================


def build_contingency_matrices(ctrl_freq_mat, ctrl_cov_mat, cond_freq_mat, cond_cov_mat):
    ctrl_freq_safe = np.nan_to_num(ctrl_freq_mat, nan=0.0)
    ctrl_cov_safe  = np.nan_to_num(ctrl_cov_mat,  nan=0.0)
    cond_freq_safe = np.nan_to_num(cond_freq_mat, nan=0.0)
    cond_cov_safe  = np.nan_to_num(cond_cov_mat,  nan=0.0)

    ctrl_mod = np.round(ctrl_freq_safe * ctrl_cov_safe).astype(int)
    cond_mod = np.round(cond_freq_safe * cond_cov_safe).astype(int)
    ctrl_non = np.clip(np.round(ctrl_cov_safe).astype(int) - ctrl_mod, 0, None)
    cond_non = np.clip(np.round(cond_cov_safe).astype(int) - cond_mod, 0, None)

    return ctrl_mod, ctrl_non, cond_mod, cond_non, ctrl_cov_safe, cond_cov_safe


# ==============================
#     Fisher exact text for the data
# ==============================

def fisher_site(row):
    a, b, c, d = int(row[0]), int(row[1]), int(row[2]), int(row[3])
    try:
        odds, pval = fisher_exact([[a, b], [c, d]])
        return float(odds), float(pval)
    except Exception:
        return np.nan, 1.0

# ==============================
#     Logistic regression for the data
# ==============================

def one_glm(y, X, trials):
    """
    LRT for the 'condition' effect with McCullagh-Nelder overdispersion (matches methylKit MN).
    Returns (effect_size, p_value).
    """
    try:
        # full = intercept + condition ; null = intercept only
        full = sm.GLM(y, X, family=sm.families.Binomial(), var_weights=trials).fit(disp=False)
        null = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), var_weights=trials).fit(disp=False)

        lr = null.deviance - full.deviance          # likelihood-ratio statistic (1 dof)

        # --- overdispersion correction (remove these 3 lines for plain LRT) ---
        phi = full.pearson_chi2 / full.df_resid     # dispersion: Pearson chi2 / residual dof
        phi = max(phi, 1.0)                          # only inflate, never shrink (methylKit's rule)
        p_value = float(fdist.sf(lr / phi, 1, full.df_resid))   # scaled -> F-test
        # for plain LRT instead:  p_value = float(chi2.sf(lr, 1))

        return float(full.params[1]), p_value
    except Exception:
        return np.nan, np.nan
