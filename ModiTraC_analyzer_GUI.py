"""
ModiTraC Methylation Analysis Viewer
=====================================
Libraries:
  - pandas        : dict of DataFrames, one per chromosome
  - numpy         : fake TSV data for transcript plot only
  - plotly        : all interactive plots (volcano, gene bar, transcript)
  - PyQt5         : native desktop window + all UI panels
  - PyQtWebEngine : renders Plotly HTML inside Qt
  - ModiTraCAnalyzer : your analysis class

Install:
    pip install pandas numpy plotly PyQt5 PyQtWebEngine

Run:
    python methylation_viewer.py
"""

import sys
import tempfile
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QScrollArea, QDialog,
    QGridLayout, QVBoxLayout, QHBoxLayout, QSplitter,
    QPushButton, QLabel, QFrame, QSizePolicy, QSpinBox,
    QListWidget, QListWidgetItem, QAbstractItemView, QComboBox,
)
from PyQt5.QtWebEngineWidgets import QWebEngineView
from PyQt5.QtCore import Qt, QUrl, QByteArray
from PyQt5.QtSvg import QSvgWidget

from ModiTraC_analyzer import ModiTraCAnalyzer


# ══════════════════════════════════════════════════════════════
# 1.  CONSTANTS
# ══════════════════════════════════════════════════════════════

CHROMOSOMES = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY", "chrM"]

# ── p-value mode for ALL plots ────────────────────────────────────────
# Flip this ONE value to switch every plot (volcano, significance counts,
# transcript track) between the raw and the Benjamini-Hochberg adjusted
# p-value:
#     "p_val" → raw p-value          "p_adj" → BH-adjusted (FDR) p-value
PVAL_MODE = "p_val"

def resolve_pval_cols(df=None):
    """Column names + axis label for the active PVAL_MODE.

    Returns (p_column, neglog10_column, axis_label). Falls back to the raw
    p_val columns when the adjusted ones are absent from `df` — e.g. the
    transcript-level Fisher results carry no p_adj column yet.
    """
    if PVAL_MODE == "p_adj" and (df is None or "p_adj" in getattr(df, "columns", ())):
        return "p_adj", "neg_log_p_adj", "p_adj"
    return "p_val", "neg_log_p", "p-value"

CHR_LENGTHS = {
    "chr1": 248_956_422, "chr2": 242_193_529, "chr3": 198_295_559,
    "chr4": 190_214_555, "chr5": 181_538_259, "chr6": 170_805_979,
    "chr7": 159_345_973, "chr8": 145_138_636, "chr9": 138_394_717,
    "chr10": 133_797_422, "chr11": 135_086_622, "chr12": 133_275_309,
    "chr13": 114_364_328, "chr14": 107_043_718, "chr15": 101_991_189,
    "chr16":  90_338_345, "chr17":  83_257_441, "chr18":  80_373_285,
    "chr19":  58_617_616, "chr20":  64_444_167, "chr21":  46_709_983,
    "chr22":  50_818_468, "chrX": 156_040_895, "chrY":  57_227_415,
    "chrM":      16_569,  # mitochondrial chromosome
}

# Module-level data containers — populated by LauncherWindow before MainWindow opens
moditrac_analyzer : ModiTraCAnalyzer = ModiTraCAnalyzer()   # initialised on startup
moditrac_analyzer.data_folder = ""   # set by launcher step 1
moditrac_analyzer.tsv_path    = ""   # set by launcher step 6
moditrac_analyzer.gtf_file    = ""   # set by launcher step 7
moditrac_analyzer._save_folder_path = ""   # set by launcher step 2
moditrac_analyzer.p_var       = "p_val"   # significance variable: "p_val" or "p_adj" (set by launcher, step 8)
methylation_data : dict = {}   # dict[chr -> DataFrame] with position, delta_freq, distance, log2FC, p_val, neg_log_p, p_adj, neg_log_p_adj
gene_data        : dict = {}   # dict[chr -> DataFrame] with gene_name, count


# ══════════════════════════════════════════════════════════════
# 2.  TRANSCRIPT TRACKBACK
# ══════════════════════════════════════════════════════════════

def filter_transcripts_with_data(transcripts: list, data_folder: str) -> list:
    """
    Given a list of transcript IDs (short form, e.g. ENST00000456328.2),
    return only those that appear in at least one TSV file in data_folder.
    Matching is done on the prefix before the first '|' in the TSV transcript column.
    """
    if not transcripts or not data_folder or not os.path.isdir(data_folder):
        return transcripts
    tx_set = set(transcripts)
    found  = set()
    for fname in os.listdir(data_folder):
        if not fname.endswith(".tsv"):
            continue
        fpath = os.path.join(data_folder, fname)
        try:
            df = pd.read_csv(fpath, sep="\t", usecols=["transcript"])
            # Extract short ID (before first '|')
            short_ids = df["transcript"].str.split("|").str[0].unique()
            found.update(tx_set & set(short_ids))
        except Exception:
            continue
        if found == tx_set:
            break   # all found early, no need to scan more files
    # Preserve original order
    return [tx for tx in transcripts if tx in found]


def get_relevant_transcripts(chrom: str, gtf_file: str, n_top: int) -> list[str]:
    """
    Calls moditrac_analyzer.get_transcripts_for_genes(chrom, gtf_file, n_top).
    Returns moditrac_analyzer.Relevant_chr_transcripts (may be empty list).
    """
    moditrac_analyzer.get_transcripts_for_genes(chrom, gtf_file, n_top)
    result = moditrac_analyzer.Relevant_chr_transcripts
    if result is None or (hasattr(result, '__len__') and len(result) == 0):
        return []
    return list(result)


# ══════════════════════════════════════════════════════════════
# 4.  CHROMOSOME IDEOGRAM  (SVG)
# ══════════════════════════════════════════════════════════════

def chromosome_svg(chrom: str, df: pd.DataFrame, width=60, height=140) -> str:
    cx       = width // 2
    body_top = 8
    body_bot = height - 8
    body_h   = body_bot - body_top
    arm_w    = 8
    cen_y    = body_top + body_h * 0.45

    chrom_idx = CHROMOSOMES.index(chrom) if chrom in CHROMOSOMES else 0
    rng_local = np.random.default_rng(chrom_idx * 17 + 3)
    n_bands   = 10
    band_h    = body_h / n_bands
    bands_svg = ""
    for i in range(n_bands):
        alpha = rng_local.uniform(0.05, 0.40)
        shade = int(rng_local.uniform(80, 200))
        y0    = body_top + i * band_h
        bands_svg += (
            f'<rect x="{cx - arm_w}" y="{y0:.1f}" width="{arm_w * 2}" '
            f'height="{band_h:.1f}" '
            f'fill="rgba({shade},{shade + 30},255,{alpha:.2f})"/>'
        )

    chr_len = CHR_LENGTHS.get(chrom, 100_000_000)
    # Significance dots — same rule as the volcano/counts: active p-value + |distance|
    pcol, _, _ = resolve_pval_cols(df)
    sig = (df[(df[pcol] < 0.05) & (df["distance"].abs() >= DIST_THRESH)]
           if (pcol in df.columns and "distance" in df.columns) else pd.DataFrame())
    dot_svg = ""
    for _, row in sig.iterrows():
        rel    = row["position"] / chr_len
        dot_y  = body_top + rel * body_h
        color  = "#ff4d6d" if row.get("distance", 0) > 0 else "#4cc9f0"
        side_x = cx + arm_w + 4 if row.get("distance", 0) > 0 else cx - arm_w - 4
        dot_svg += (
            f'<circle cx="{side_x}" cy="{dot_y:.1f}" '
            f'r="2" fill="{color}" opacity="0.85"/>'
        )

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="clip_{chrom}">
      <rect x="{cx - arm_w}" y="{body_top}" width="{arm_w * 2}"
            height="{body_h}" rx="{arm_w}" ry="{arm_w}"/>
    </clipPath>
  </defs>
  <rect x="{cx - arm_w}" y="{body_top}" width="{arm_w * 2}" height="{body_h}"
        rx="{arm_w}" ry="{arm_w}" fill="#12123a" stroke="{BORDER_LIGHT}" stroke-width="1"/>
  <g clip-path="url(#clip_{chrom})">{bands_svg}</g>
  <ellipse cx="{cx}" cy="{cen_y:.1f}" rx="{arm_w + 1}" ry="5"
           fill="#1a1a50" stroke="#7c3aed" stroke-width="1.5"/>
  {dot_svg}
</svg>"""


# ══════════════════════════════════════════════════════════════
# 5.  PLOTLY HTML BUILDERS
# ══════════════════════════════════════════════════════════════

PVAL_THRESH  = 0.05     # uses p_val (raw)
DIST_THRESH  = 3.0      # |distance| threshold — drives significance everywhere + volcano x-axis
MDIFF_THRESH = 3.0      # delta_freq threshold (%) — frequency-difference track only
XAXIS_RANGE  = 100      # fixed x-axis limits: delta_freq is always in [-100, 100]


def _write_tmp_html(html: str) -> str:
    tmp = tempfile.NamedTemporaryFile(
        delete=False, suffix=".html", mode="w", encoding="utf-8"
    )
    tmp.write(html)
    tmp.close()
    return tmp.name


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  TEMPORARY — VOLCANO POINT DUMP — REMOVE LATER                            ║
# ║  Writes every plotted volcano point (all chromosomes, significant and not) ║
# ║  to a TSV so the figure can be rebuilt outside the GUI.                    ║
# ║  TO REMOVE: delete this whole block AND the single call marked             ║
# ║  "TEMP — REMOVE LATER" at the top of make_volcano_html().                  ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
def _dump_volcano_points() -> None:
    try:
        out_dir = getattr(moditrac_analyzer, "_save_folder_path", "") or os.getcwd()
        frames = []
        for chrom, d in methylation_data.items():
            if d is None or d.empty:
                continue
            pcol, nlpcol, _ = resolve_pval_cols(d)
            pos_col = "positions" if "positions" in d.columns else "position"
            out = pd.DataFrame({
                "chrom":         chrom,
                "position":      d[pos_col],
                "x_distance":    d["distance"],      # exactly what the volcano plots on x
                "y_neg_log_p":   d[nlpcol],          # exactly what the volcano plots on y
                "delta_freq":    d["delta_freq"],
                "log2FC":        d.get("log2FC", np.nan),
                "p_val":         d.get("p_val", np.nan),
                "p_adj":         d.get("p_adj", np.nan),
                "neg_log_p":     d.get("neg_log_p", np.nan),
                "neg_log_p_adj": d.get("neg_log_p_adj", np.nan),
                "pval_mode":     PVAL_MODE,          # which p column drove the colouring
            })
            # same classification as the plot's classify(), so colours can be reproduced
            sig = d[pcol] < PVAL_THRESH
            out["group"] = np.where(sig & (d["distance"] >= DIST_THRESH), "Hypermethylated",
                            np.where(sig & (d["distance"] <= -DIST_THRESH), "Hypomethylated",
                                     "Not significant"))
            frames.append(out)
        if frames:
            allpts = pd.concat(frames, ignore_index=True)
            path = os.path.join(out_dir, f"modification_analysis_all_genes_raw_{PVAL_MODE}.tsv")
            allpts.to_csv(path, sep="\t", index=False)
            counts = allpts["group"].value_counts().to_dict()
            print(f"[TEMP] volcano points -> {path}  ({len(allpts)} rows, {counts})")
    except Exception as e:
        print(f"[TEMP] volcano point dump failed: {e}")
# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  END TEMPORARY — VOLCANO POINT DUMP                                       ║
# ╚═══════════════════════════════════════════════════════════════════════════╝


def make_volcano_html(chrom: str) -> str:
    """
    Interactive Plotly volcano plot, matching Generate_volcano_plots style:
      - x = distance,  symmetric auto-scaled range
      - y = neg_log_p
      - threshold lines at p_val=0.05 (y) and distance=±DIST_THRESH (x)
      - gray  = not significant
      - blue  = distance <= -DIST_THRESH  AND  p < 0.05
      - red   = distance >=  DIST_THRESH  AND  p < 0.05
      - hover shows genomic position label
    """
    _dump_volcano_points()   # TEMP — REMOVE LATER (see block above)

    df = methylation_data[chrom].copy()

    # Determine position column name (handles both 'position' and 'positions')
    pos_col = "positions" if "positions" in df.columns else "position"

    # Active p-value columns/label (raw or BH-adjusted) — see PVAL_MODE
    pcol, nlpcol, plabel = resolve_pval_cols(df)

    def classify(row):
        if row[pcol] < PVAL_THRESH and row["distance"] >= DIST_THRESH:
            return "Hypermethylated"
        if row[pcol] < PVAL_THRESH and row["distance"] <= -DIST_THRESH:
            return "Hypomethylated"
        return "Not significant"

    df["group"] = df.apply(classify, axis=1)

    # Colors match Generate_volcano_plots: gray / blue / red
    color_map = {
        "Not significant": "#475569",   # gray
        "Hypermethylated": "#ef4444",   # red  (significant increase)
        "Hypomethylated" : "#3b82f6",   # blue (significant decrease)
    }

    traces = []
    for grp, color in color_map.items():
        sub = df[df["group"] == grp]
        traces.append(go.Scatter(
            x=sub["distance"], y=sub[nlpcol],
            mode="markers", name=grp,
            marker=dict(color=color, size=7, opacity=0.75 if grp == "Not significant" else 0.85,
                        line=dict(width=0.5, color="white")),
            text=sub[pos_col].astype(str),
            customdata=sub[["distance", "delta_freq", "log2FC", pcol]].values,
            hovertemplate=(
                "<b>Position: %{text}</b><br>"
                "Distance: %{customdata[0]:.2f}<br>"
                "Δ Freq: %{customdata[1]:.2f}%<br>"
                "log2FC: %{customdata[2]:.4f}<br>"
                f"{plabel}: %{{customdata[3]:.2e}}<br>"
                f"−log₁₀({plabel}): %{{y:.3f}}<extra></extra>"
            ),
        ))

    ymax = df[nlpcol].replace([np.inf, -np.inf], np.nan).dropna().max()
    ymax = (ymax * 1.1) if (ymax and not np.isnan(ymax)) else 10

    # distance is unbounded (unlike delta_freq's fixed ±100), so scale the x-axis
    # symmetrically to the data, never tighter than the threshold lines.
    xmax = df["distance"].replace([np.inf, -np.inf], np.nan).abs().max()
    xmax = max(xmax * 1.1, DIST_THRESH * 1.5) if (xmax and not np.isnan(xmax)) else DIST_THRESH * 1.5

    pval_line_y = -np.log10(PVAL_THRESH)   # = 1.301, matching ax.axhline(y=1.29)

    fig = go.Figure(data=traces, layout=go.Layout(
        title=dict(
            text=f"<b>{chrom}</b> — Differential stochiometry Volcano",
            font=dict(family="monospace", size=15, color="#e2e8f0"), x=0.5,
        ),
        xaxis=dict(
            title_text="Distance (Δ freq / sigma)",
            range=[-xmax, xmax],   # symmetric, auto-scaled to the data
            zeroline=True, zerolinecolor=BORDER_LIGHT, gridcolor=BORDER_COL,
            tickfont=dict(color="#94a3b8"), title_font=dict(color="#94a3b8"),
        ),
        yaxis=dict(
            title_text=f"−log₁₀({plabel})", range=[0, ymax], gridcolor=BORDER_COL,
            tickfont=dict(color="#94a3b8"), title_font=dict(color="#94a3b8"),
        ),
        legend=dict(font=dict(color="#e2e8f0"), bgcolor="rgba(0,0,0,0)"),
        paper_bgcolor=DARK_BG, plot_bgcolor=PANEL_BG, dragmode="zoom",
        margin=dict(l=50, r=20, t=50, b=50),
        shapes=[
            # horizontal p-value threshold line
            dict(type="line",
                 x0=-xmax, x1=xmax,
                 y0=pval_line_y, y1=pval_line_y,
                 line=dict(color="#64748b", dash="dash", width=1)),
            # vertical +distance threshold line
            dict(type="line",
                 x0=DIST_THRESH, x1=DIST_THRESH, y0=0, y1=ymax,
                 line=dict(color="#64748b", dash="dash", width=1)),
            # vertical -distance threshold line
            dict(type="line",
                 x0=-DIST_THRESH, x1=-DIST_THRESH, y0=0, y1=ymax,
                 line=dict(color="#64748b", dash="dash", width=1)),
        ],
    ))
    return fig.to_html(full_html=True, include_plotlyjs="cdn", config={"scrollZoom": True})


def make_top_genes_html(chrom: str, top_n: int) -> str:
    df     = gene_data[chrom]
    top    = df.nlargest(top_n, "count").sort_values("count")
    n      = len(top)
    colors = [f"hsl({int(260 - i * 180 / max(n-1, 1))}, 80%, 60%)" for i in range(n)]

    fig = go.Figure(go.Bar(
        x=top["count"], y=top["gene_name"], orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=top["count"], textposition="outside",
        textfont=dict(color="#94a3b8", size=11),
        hovertemplate="<b>%{y}</b><br>Count: %{x}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text=f"<b>{chrom}</b> — Top {top_n} Genes by Count",
                   font=dict(family="monospace", size=15, color="#e2e8f0"), x=0.5),
        xaxis=dict(title_text="Counts", gridcolor=BORDER_COL,
                   tickfont=dict(color="#94a3b8"), title_font=dict(color="#94a3b8")),
        yaxis=dict(tickfont=dict(color="#e2e8f0", size=11), automargin=True),
        paper_bgcolor=DARK_BG, plot_bgcolor=PANEL_BG, dragmode="zoom",
        margin=dict(l=10, r=60, t=50, b=50), showlegend=False,
    )
    return fig.to_html(full_html=True, include_plotlyjs="cdn", config={"scrollZoom": True})


def make_transcript_html(
    transcript_id: str,
    ctrl_df: pd.DataFrame,
    cond_df: pd.DataFrame,
    fisher_df: pd.DataFrame | None = None,
) -> str:
    """
    Four-row subplot:
      row 1 — Control avg mod frequency
      row 2 — Condition avg mod frequency
      row 3 — Difference (cond − ctrl), with Fisher-significant positions
               marked as star markers (★) when p < 0.05 AND |distance| >= DIST_THRESH
      row 4 — Fisher −log10(p-value) per position, with significance threshold line
    """
    DIFF_THRESH    = MDIFF_THRESH / 100.0   # convert % to fraction for difference plot

    # Compute transcript length from the actual data
    max_pos = 0
    if not ctrl_df.empty:
        max_pos = max(max_pos, int(ctrl_df["position_0"].max()))
    if not cond_df.empty:
        max_pos = max(max_pos, int(cond_df["position_0"].max()))
    if fisher_df is not None and not fisher_df.empty:
        max_pos = max(max_pos, int(fisher_df["position_0"].max()))
    TRANSCRIPT_LEN = max_pos + 1

    x_axis = np.arange(TRANSCRIPT_LEN)

    def _to_trace(df: pd.DataFrame) -> np.ndarray:
        arr = np.zeros(TRANSCRIPT_LEN)
        if df.empty:
            return arr
        pos = df["position_0"].astype(int).clip(0, TRANSCRIPT_LEN - 1)
        arr[pos.values] = df["average_mod_frequency"].values
        return arr

    ctrl_trace = _to_trace(ctrl_df)
    cond_trace = _to_trace(cond_df)
    diff_trace = cond_trace - ctrl_trace   # positive = condition higher

    # Masks for the difference plot (raw delta only, no Fisher)
    up_mask   = diff_trace >  DIFF_THRESH
    down_mask = diff_trace < -DIFF_THRESH

    # Fisher significance mask — positions where p < 0.05 AND |distance| >= DIST_THRESH
    has_fisher = fisher_df is not None and not fisher_df.empty
    # Active p-value column (raw or BH-adjusted) — falls back to p_val when
    # the transcript Fisher results have no p_adj column. See PVAL_MODE.
    t_pcol, _, _ = resolve_pval_cols(fisher_df)
    sig_positions = set()
    fisher_neg_log_p = np.full(TRANSCRIPT_LEN, 0.0)
    if has_fisher:
        sig_rows = fisher_df[fisher_df["significant"]]
        sig_positions = set(sig_rows["position_0"].astype(int).values)
        for _, row in fisher_df.iterrows():
            pos = int(row["position_0"])
            if 0 <= pos < TRANSCRIPT_LEN:
                pv = row[t_pcol]
                if pv is not None and not (isinstance(pv, float) and np.isnan(pv)):
                    fisher_neg_log_p[pos] = -np.log10(pv) if pv > 0 else 50

    n_rows = 4 if has_fisher else 3
    row_heights = [0.25, 0.25, 0.25, 0.25] if has_fisher else [0.33, 0.33, 0.34]
    subplot_titles = [
        "Control — avg mod frequency",
        "Condition — avg mod frequency",
        "Difference (Condition − Control)",
    ]
    if has_fisher:
        n_sig = len(sig_positions)
        subplot_titles.append(f"Fisher Exact Test  −log₁₀(p)  [{n_sig} significant positions]")

    fig = make_subplots(
        rows=n_rows, cols=1,
        shared_xaxes=True,
        subplot_titles=subplot_titles,
        vertical_spacing=0.06,
        row_heights=row_heights,
    )

    # ── Row 1: Control ────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=x_axis, y=ctrl_trace,
        mode="lines", name="Control",
        line=dict(color="#3b82f6", width=1.5),
        fill="tozeroy", fillcolor="rgba(59,130,246,0.15)",
        hovertemplate="Position: %{x}<br>Avg mod freq: %{y:.4f}<extra>Control</extra>",
    ), row=1, col=1)

    # ── Row 2: Condition ──────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=x_axis, y=cond_trace,
        mode="lines", name="Condition",
        line=dict(color="#ef4444", width=1.5),
        fill="tozeroy", fillcolor="rgba(239,68,68,0.15)",
        hovertemplate="Position: %{x}<br>Avg mod freq: %{y:.4f}<extra>Condition</extra>",
    ), row=2, col=1)

    # ── Row 3: Difference — gray baseline ─────────────────────
    fig.add_trace(go.Scatter(
        x=x_axis, y=diff_trace,
        mode="lines", name="Difference",
        line=dict(color="#475569", width=1),
        hovertemplate="Position: %{x}<br>Diff: %{y:.4f}<extra>Δ</extra>",
        showlegend=True,
    ), row=3, col=1)

    # Red markers: condition > control by >5%
    if up_mask.any():
        fig.add_trace(go.Scatter(
            x=x_axis[up_mask], y=diff_trace[up_mask],
            mode="markers", name="Condition ↑ >5%",
            marker=dict(color="#ef4444", size=5, opacity=0.9),
            hovertemplate="Position: %{x}<br>Diff: %{y:.4f}<extra>Cond higher</extra>",
        ), row=3, col=1)

    # Blue markers: control > condition by >5%
    if down_mask.any():
        fig.add_trace(go.Scatter(
            x=x_axis[down_mask], y=diff_trace[down_mask],
            mode="markers", name="Control ↑ >5%",
            marker=dict(color="#3b82f6", size=5, opacity=0.9),
            hovertemplate="Position: %{x}<br>Diff: %{y:.4f}<extra>Ctrl higher</extra>",
        ), row=3, col=1)

    # Fisher-significant star markers on the difference plot
    if sig_positions:
        sig_pos_arr = np.array(sorted(sig_positions))
        sig_pos_arr = sig_pos_arr[(sig_pos_arr >= 0) & (sig_pos_arr < TRANSCRIPT_LEN)]
        if len(sig_pos_arr) > 0:
            sig_diffs = diff_trace[sig_pos_arr]
            # Lookup p-values for hover
            sig_pvals = []
            for p in sig_pos_arr:
                row_match = fisher_df[fisher_df["position_0"] == p]
                sig_pvals.append(row_match[t_pcol].values[0] if len(row_match) > 0 else 1.0)
            fig.add_trace(go.Scatter(
                x=sig_pos_arr, y=sig_diffs,
                mode="markers",
                name=f"Fisher Significant (p<0.05 & |dist| ≥ {DIST_THRESH:g})",
                marker=dict(
                    color="#fbbf24", size=10, opacity=1.0,
                    symbol="star", line=dict(width=1, color="#f59e0b"),
                ),
                customdata=np.array(sig_pvals),
                hovertemplate=(
                    "Position: %{x}<br>Diff: %{y:.4f}<br>"
                    "Fisher p-val: %{customdata:.2e}<extra>★ Significant</extra>"
                ),
            ), row=3, col=1)

    # Threshold dashed lines on the difference plot
    for thresh, col in [(DIFF_THRESH, "#ef4444"), (-DIFF_THRESH, "#3b82f6")]:
        fig.add_hline(
            y=thresh, line=dict(color=col, dash="dash", width=1),
            row=3, col=1,
        )

    # ── Row 4: Fisher −log10(p-value) ─────────────────────────
    if has_fisher:
        # Only plot positions that have data (non-zero −log10 p)
        fisher_pos = fisher_df["position_0"].astype(int).values
        fisher_nlp = np.array([
            -np.log10(p) if (p is not None and not np.isnan(p) and p > 0) else 50
            for p in fisher_df[t_pcol].values
        ])
        fisher_delta = fisher_df["delta_freq"].values
        fisher_dist = fisher_df["distance"].values
        fisher_is_sig = fisher_df["significant"].values

        # Non-significant points (gray)
        ns_mask = ~fisher_is_sig
        if ns_mask.any():
            fig.add_trace(go.Scatter(
                x=fisher_pos[ns_mask], y=fisher_nlp[ns_mask],
                mode="markers", name="Not significant",
                marker=dict(color="#475569", size=4, opacity=0.6),
                hovertemplate=(
                    "Position: %{x}<br>−log₁₀(p): %{y:.3f}<extra>NS</extra>"
                ),
            ), row=4, col=1)

        # Significant hyper (condition higher, red). Split by sign of distance so every
        # significant position is drawn — significance already requires |dist| ≥ DIST_THRESH,
        # so re-applying the cutoff here would be redundant.
        sig_hyper = fisher_is_sig & (fisher_dist > 0)
        if sig_hyper.any():
            fig.add_trace(go.Scatter(
                x=fisher_pos[sig_hyper], y=fisher_nlp[sig_hyper],
                mode="markers", name=f"Sig. Hyper (dist ≥ +{DIST_THRESH:g})",
                marker=dict(color="#ef4444", size=7, opacity=0.9,
                            symbol="star", line=dict(width=0.5, color="white")),
                customdata=np.column_stack([fisher_dist[sig_hyper], fisher_delta[sig_hyper]]),
                hovertemplate=(
                    "Position: %{x}<br>−log₁₀(p): %{y:.3f}<br>"
                    "Distance: %{customdata[0]:.2f}<br>"
                    "Δ freq: %{customdata[1]:.2f}%<extra>★ Hyper</extra>"
                ),
            ), row=4, col=1)

        # Significant hypo (condition lower, blue). See note above on sign-based split.
        sig_hypo = fisher_is_sig & (fisher_dist < 0)
        if sig_hypo.any():
            fig.add_trace(go.Scatter(
                x=fisher_pos[sig_hypo], y=fisher_nlp[sig_hypo],
                mode="markers", name=f"Sig. Hypo (dist ≤ −{DIST_THRESH:g})",
                marker=dict(color="#3b82f6", size=7, opacity=0.9,
                            symbol="star", line=dict(width=0.5, color="white")),
                customdata=np.column_stack([fisher_dist[sig_hypo], fisher_delta[sig_hypo]]),
                hovertemplate=(
                    "Position: %{x}<br>−log₁₀(p): %{y:.3f}<br>"
                    "Distance: %{customdata[0]:.2f}<br>"
                    "Δ freq: %{customdata[1]:.2f}%<extra>★ Hypo</extra>"
                ),
            ), row=4, col=1)

        # Significance threshold line at p=0.05 → −log10(0.05) ≈ 1.301
        fig.add_hline(
            y=-np.log10(0.05), line=dict(color="#fbbf24", dash="dash", width=1),
            row=4, col=1,
        )

    axis_style = dict(gridcolor=BORDER_COL, tickfont=dict(color="#94a3b8"),
                      title_font=dict(color="#94a3b8"), zerolinecolor=BORDER_LIGHT)
    fig.update_layout(
        title=dict(
            text=f"<b>{transcript_id}</b> — Modification Frequency along Transcript",
            font=dict(family="monospace", size=14, color="#e2e8f0"), x=0.5,
        ),
        paper_bgcolor=DARK_BG, plot_bgcolor=PANEL_BG, dragmode="zoom",
        legend=dict(font=dict(color="#e2e8f0"), bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=60, r=20, t=60, b=50), height=1100 if has_fisher else 860,
    )
    fig.update_xaxes(**axis_style, title_text="Transcript Position (nt)",
                     range=[0, TRANSCRIPT_LEN - 1])
    # Rows 1 & 2: frequency range [0, 1]
    fig.update_yaxes(**axis_style, title_text="Avg Mod Freq", range=[0, 1], row=1, col=1)
    fig.update_yaxes(**axis_style, title_text="Avg Mod Freq", range=[0, 1], row=2, col=1)
    # Row 3: difference range centred on 0
    diff_abs_max = max(abs(diff_trace.min()), abs(diff_trace.max()), DIFF_THRESH * 1.5)
    fig.update_yaxes(**axis_style, title_text="Δ Mod Freq",
                     range=[-diff_abs_max, diff_abs_max],
                     zeroline=True, zerolinewidth=1,
                     row=3, col=1)
    # Row 4: Fisher −log10(p)
    if has_fisher:
        nlp_max = fisher_neg_log_p.max() if fisher_neg_log_p.max() > 0 else 5
        fig.update_yaxes(**axis_style, title_text="−log₁₀(p)",
                         range=[0, nlp_max * 1.1],
                         row=4, col=1)

    for ann in fig.layout.annotations:
        ann.font.color = "#94a3b8"
        ann.font.size  = 12

    return fig.to_html(full_html=True, include_plotlyjs="cdn", config={"scrollZoom": True})


# ══════════════════════════════════════════════════════════════
# 6.  COLOUR / STYLE CONSTANTS
# ══════════════════════════════════════════════════════════════

DARK_BG      = "#0a0a1a"
CARD_BG      = "#111128"
PANEL_BG     = "#141432"
BORDER_COL   = "#252545"
BORDER_LIGHT = "#353560"
ACCENT       = "#a78bfa"
TEXT_MAIN    = "#e2e8f0"
TEXT_MUTED   = "#64748b"
HYPER_COL    = "#ff4d6d"
HYPO_COL     = "#4cc9f0"

BTN_STYLE = f"""
    QPushButton {{
        background: {BORDER_COL}; color: {TEXT_MAIN};
        border: 1px solid {BORDER_LIGHT}; border-radius: 6px;
        padding: 0 14px; font-family: monospace; font-size: 12px;
    }}
    QPushButton:hover {{ background: {BORDER_LIGHT}; }}
"""
BTN_ACCENT_STYLE = f"""
    QPushButton {{
        background: #3b1f6e; color: {TEXT_MAIN};
        border: 1px solid {ACCENT}; border-radius: 6px;
        padding: 0 14px; font-family: monospace; font-size: 12px;
    }}
    QPushButton:hover {{ background: #4c2a8a; }}
"""
SPINBOX_STYLE = f"""
    QSpinBox {{
        background: {BORDER_COL}; color: {TEXT_MAIN};
        border: 1px solid {BORDER_LIGHT}; border-radius: 6px;
        padding: 4px 8px; font-family: monospace; font-size: 12px;
    }}
"""
LABEL_STYLE = f"color: {TEXT_MUTED}; font-family: monospace; font-size: 12px;"


# ══════════════════════════════════════════════════════════════
# 7.  TRANSCRIPT WINDOW
# ══════════════════════════════════════════════════════════════

class TranscriptWindow(QDialog):
    def __init__(self, transcripts: list[str], chrom: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Transcripts — {chrom}")
        self.resize(1200, 750)
        self.setStyleSheet(f"background: {DARK_BG};")
        self._chrom          = chrom
        self._tmp_plot       = None
        self._current_tx_id  = None    # last selected transcript
        self._current_ctrl   = None    # last ctrl DataFrame
        self._current_cond   = None    # last cond DataFrame
        self._current_fisher = None    # last Fisher test results

        root = QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # Left: transcript list
        left = QWidget()
        left.setFixedWidth(300)
        left.setStyleSheet(f"background: {PANEL_BG}; border-radius: 6px;")
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(10, 10, 10, 10)
        left_layout.setSpacing(8)

        list_title = QLabel("Select a transcript")
        list_title.setStyleSheet(
            f"color: {ACCENT}; font-family: monospace; font-size: 13px; font-weight: bold;"
        )
        left_layout.addWidget(list_title)

        if transcripts:
            count_lbl = QLabel(f"{len(transcripts)} transcript(s) found")
        else:
            count_lbl = QLabel("No relevant transcripts found for these genes.")
        count_lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-family: monospace; font-size: 11px;")
        count_lbl.setWordWrap(True)
        left_layout.addWidget(count_lbl)

        self.list_widget = QListWidget()
        self.list_widget.setStyleSheet(f"""
            QListWidget {{
                background: {DARK_BG}; border: 1px solid {BORDER_COL};
                border-radius: 4px; color: {TEXT_MAIN};
                font-family: monospace; font-size: 11px;
            }}
            QListWidget::item {{ padding: 6px 8px; }}
            QListWidget::item:selected {{
                background: #3b1f6e; color: {TEXT_MAIN};
                border-left: 3px solid {ACCENT};
            }}
            QListWidget::item:hover {{ background: {BORDER_COL}; }}
        """)
        self.list_widget.setSelectionMode(QAbstractItemView.SingleSelection)
        for tx in transcripts:
            self.list_widget.addItem(QListWidgetItem(tx))
        self.list_widget.itemClicked.connect(self._on_transcript_selected)
        left_layout.addWidget(self.list_widget)

        self.save_btn = QPushButton("💾  Save Transcript Data")
        self.save_btn.setFixedHeight(36)
        self.save_btn.setCursor(Qt.PointingHandCursor)
        self.save_btn.setStyleSheet(BTN_ACCENT_STYLE)
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self._save_transcript_data)
        left_layout.addWidget(self.save_btn)

        self.save_all_btn = QPushButton("💾  Save All Transcripts")
        self.save_all_btn.setFixedHeight(36)
        self.save_all_btn.setCursor(Qt.PointingHandCursor)
        self.save_all_btn.setStyleSheet(BTN_ACCENT_STYLE)
        self.save_all_btn.clicked.connect(self._save_all_transcript_data)
        left_layout.addWidget(self.save_all_btn)
        root.addWidget(left)

        # Right: plot
        right = QWidget()
        right.setStyleSheet(f"background: {PANEL_BG}; border-radius: 6px;")
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(10, 10, 10, 10)
        self.plot_web = QWebEngineView()
        self.plot_web.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._show_placeholder("← Select a transcript<br>to view its modification profile")
        right_layout.addWidget(self.plot_web)
        root.addWidget(right)

    def _show_placeholder(self, msg: str):
        self.plot_web.setHtml(
            f"""<html><body style="background:{PANEL_BG};display:flex;
            align-items:center;justify-content:center;height:100vh;margin:0">
            <p style="color:{BORDER_LIGHT};font-family:monospace;font-size:14px;text-align:center">
            {msg}</p></body></html>"""
        )

    def _on_transcript_selected(self, item: QListWidgetItem):
        tx_id = item.text()
        self._show_placeholder(f"Loading data for<br><b>{tx_id}</b>…")
        QApplication.processEvents()
        ctrl_df, cond_df = moditrac_analyzer.Build_transcript_data(
            moditrac_analyzer.data_folder, moditrac_analyzer.tsv_path, tx_id)
        if ctrl_df.empty and cond_df.empty:
            self._show_placeholder(
                f"No data found for transcript<br><b>{tx_id}</b><br>"
                "Check that the transcript folder contains matching TSV files."
            )
            self.save_btn.setEnabled(False)
            return
        # Run Fisher exact test per position
        self._show_placeholder(
            f"Running Fisher exact test for<br><b>{tx_id}</b>…"
        )
        QApplication.processEvents()
        fisher_df = moditrac_analyzer.Transcript_fisher_test(
            moditrac_analyzer.data_folder, moditrac_analyzer.tsv_path, tx_id,
            moditrac_analyzer.p_var)
        # Store for saving
        self._current_tx_id  = tx_id
        self._current_ctrl   = ctrl_df
        self._current_cond   = cond_df
        self._current_fisher = fisher_df
        self.save_btn.setEnabled(True)
        html = make_transcript_html(tx_id, ctrl_df, cond_df, fisher_df)
        if self._tmp_plot and os.path.exists(self._tmp_plot):
            os.remove(self._tmp_plot)
        self._tmp_plot = _write_tmp_html(html)
        self.plot_web.load(QUrl.fromLocalFile(self._tmp_plot))

    def _save_transcript_data(self):
        """Save unified analysis TSV: position_0, control_mod_frequency,
        condition_mod_frequency, delta_frequency  →  <chrom>/<tx>_analysis.tsv"""
        if self._current_tx_id is None:
            return
        save_folder = moditrac_analyzer.data_folder
        if hasattr(moditrac_analyzer, "_save_folder_path") and moditrac_analyzer._save_folder_path:
            save_folder = moditrac_analyzer._save_folder_path
        out_dir = os.path.join(save_folder, self._chrom)
        os.makedirs(out_dir, exist_ok=True)
        safe_tx = self._current_tx_id.replace("|", "_").replace("/", "_")
        # Merge ctrl and cond on position_0 (outer join to keep all positions)
        ctrl = self._current_ctrl.rename(columns={"average_mod_frequency": "control_mod_frequency"})
        cond = self._current_cond.rename(columns={"average_mod_frequency": "condition_mod_frequency"})
        merged = pd.merge(ctrl, cond, on="position_0", how="outer").sort_values("position_0")
        merged["control_mod_frequency"]   = merged["control_mod_frequency"].fillna(0.0)
        merged["condition_mod_frequency"] = merged["condition_mod_frequency"].fillna(0.0)
        merged["delta_frequency"] = merged["condition_mod_frequency"] - merged["control_mod_frequency"]

        # Merge Fisher exact test results if available
        if hasattr(self, "_current_fisher") and self._current_fisher is not None and not self._current_fisher.empty:
            fisher_keep = [c for c in ["position_0", "p_val", "p_adj", "distance", "significant"] if c in self._current_fisher.columns]
            fisher_cols = self._current_fisher[fisher_keep].rename(
                columns={"p_val": "fisher_p_val", "p_adj": "fisher_p_adj",
                         "distance": "fisher_distance", "significant": "fisher_significant"}
            )
            merged = pd.merge(merged, fisher_cols, on="position_0", how="left")
        out_path = os.path.join(out_dir, f"{safe_tx}_analysis.tsv")
        merged.to_csv(out_path, sep="\t", index=False)
        # Show confirmation
        self.save_btn.setText("✓  Saved!")
        self.save_btn.setEnabled(False)
        from PyQt5.QtCore import QTimer
        QTimer.singleShot(2500, lambda: (
            self.save_btn.setText("💾  Save Transcript Data"),
            self.save_btn.setEnabled(True)
        ))
        print(f"✓ Saved: {out_path}")

    def _save_all_transcript_data(self):
        """Process all transcripts in the list and save a unified TSV:
        transcript_name, position_0, control_mod_frequency,
        condition_mod_frequency, delta_frequency, fisher_p_val, fisher_significant
        → <save_folder>/<chrom>/<chrom>_full_transcript_analysis.tsv"""
        n_tx = self.list_widget.count()
        if n_tx == 0:
            return
        save_folder = moditrac_analyzer.data_folder
        if hasattr(moditrac_analyzer, "_save_folder_path") and moditrac_analyzer._save_folder_path:
            save_folder = moditrac_analyzer._save_folder_path
        out_dir = os.path.join(save_folder, self._chrom)
        os.makedirs(out_dir, exist_ok=True)

        self.save_all_btn.setEnabled(False)
        all_frames = []

        for i in range(n_tx):
            tx_id = self.list_widget.item(i).text()
            self.save_all_btn.setText(f"Processing {i + 1}/{n_tx}…")
            QApplication.processEvents()

            ctrl_df, cond_df = moditrac_analyzer.Build_transcript_data(
                moditrac_analyzer.data_folder, moditrac_analyzer.tsv_path, tx_id)
            if ctrl_df.empty and cond_df.empty:
                continue

            fisher_df = moditrac_analyzer.Transcript_fisher_test(
                moditrac_analyzer.data_folder, moditrac_analyzer.tsv_path, tx_id,
                moditrac_analyzer.p_var)

            # Merge ctrl and cond
            ctrl = ctrl_df.rename(columns={"average_mod_frequency": "control_mod_frequency"})
            cond = cond_df.rename(columns={"average_mod_frequency": "condition_mod_frequency"})
            merged = pd.merge(ctrl, cond, on="position_0", how="outer").sort_values("position_0")
            merged["control_mod_frequency"]   = merged["control_mod_frequency"].fillna(0.0)
            merged["condition_mod_frequency"] = merged["condition_mod_frequency"].fillna(0.0)
            merged["delta_frequency"] = merged["condition_mod_frequency"] - merged["control_mod_frequency"]

            # Merge Fisher results
            if fisher_df is not None and not fisher_df.empty:
                fisher_keep = [c for c in ["position_0", "p_val", "p_adj", "distance", "significant"] if c in fisher_df.columns]
                fisher_cols = fisher_df[fisher_keep].rename(
                    columns={"p_val": "fisher_p_val", "p_adj": "fisher_p_adj",
                             "distance": "fisher_distance", "significant": "fisher_significant"})
                merged = pd.merge(merged, fisher_cols, on="position_0", how="left")

            merged.insert(0, "transcript_name", tx_id)
            all_frames.append(merged)

        if all_frames:
            combined = pd.concat(all_frames, ignore_index=True)
            out_path = os.path.join(out_dir, f"{self._chrom}_full_transcript_analysis.tsv")
            combined.to_csv(out_path, sep="\t", index=False)
            print(f"✓ Saved all transcripts: {out_path}")
            self.save_all_btn.setText("✓  All Saved!")
        else:
            self.save_all_btn.setText("No data to save")

        from PyQt5.QtCore import QTimer
        QTimer.singleShot(2500, lambda: (
            self.save_all_btn.setText("💾  Save All Transcripts"),
            self.save_all_btn.setEnabled(True)
        ))

    def closeEvent(self, event):
        if self._tmp_plot and os.path.exists(self._tmp_plot):
            os.remove(self._tmp_plot)
        super().closeEvent(event)


# ══════════════════════════════════════════════════════════════
# 8.  CHROMOSOME CARD
# ══════════════════════════════════════════════════════════════

class ChromosomeCard(QFrame):
    def __init__(self, chrom: str, df: pd.DataFrame, on_click):
        super().__init__()
        self.chrom    = chrom
        self.on_click = on_click
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(90, 210)
        self.setStyleSheet(f"""
            QFrame {{ background: {CARD_BG}; border: 1px solid {BORDER_COL}; border-radius: 8px; }}
            QFrame:hover {{ border: 1px solid {ACCENT}; }}
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 6, 4, 6)
        layout.setSpacing(2)
        layout.setAlignment(Qt.AlignHCenter)

        name_lbl = QLabel(chrom)
        name_lbl.setAlignment(Qt.AlignCenter)
        name_lbl.setStyleSheet(
            "color: #94a3b8; font-family: monospace; font-size: 11px; font-weight: bold; border: none;"
        )
        layout.addWidget(name_lbl)

        svg_bytes  = QByteArray(chromosome_svg(chrom, df).encode("utf-8"))
        svg_widget = QSvgWidget()
        svg_widget.load(svg_bytes)
        svg_widget.setFixedSize(60, 140)
        svg_widget.setStyleSheet("border: none; background: transparent;")
        layout.addWidget(svg_widget, alignment=Qt.AlignHCenter)

        pcol, _, _ = resolve_pval_cols(df)
        _has_d  = pcol in df.columns and "distance" in df.columns
        n_sig   = ((df[pcol] < 0.05) & (df["distance"].abs() >= DIST_THRESH)).sum() if _has_d else 0
        n_hyper = ((df[pcol] < 0.05) & (df["distance"] >=  DIST_THRESH)).sum() if _has_d else 0
        n_hypo  = ((df[pcol] < 0.05) & (df["distance"] <= -DIST_THRESH)).sum() if _has_d else 0

        stats_lbl = QLabel(
            f'<span style="color:{HYPER_COL}">↑{n_hyper}</span> '
            f'<span style="color:{HYPO_COL}">↓{n_hypo}</span>'
        )
        stats_lbl.setAlignment(Qt.AlignCenter)
        stats_lbl.setStyleSheet("font-size: 10px; border: none;")
        layout.addWidget(stats_lbl)

        sig_lbl = QLabel(f"{n_sig} sig.")
        sig_lbl.setAlignment(Qt.AlignCenter)
        sig_lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 9px; border: none;")
        layout.addWidget(sig_lbl)

    def mousePressEvent(self, event):
        self.on_click(self.chrom)


# ══════════════════════════════════════════════════════════════
# 9.  GRID VIEW
# ══════════════════════════════════════════════════════════════

class GridView(QWidget):
    def __init__(self, data: dict, on_select):
        super().__init__()
        self.setStyleSheet(f"background: {DARK_BG};")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("border: none; background: transparent;")

        container = QWidget()
        container.setStyleSheet(f"background: {DARK_BG};")
        grid = QGridLayout(container)
        grid.setSpacing(6)
        grid.setContentsMargins(16, 16, 16, 16)

        cols = 6
        # Only show chromosomes that are present in the data dict
        available = [c for c in CHROMOSOMES if c in data]
        for idx, chrom in enumerate(available):
            card = ChromosomeCard(chrom, data[chrom], on_select)
            grid.addWidget(card, idx // cols, idx % cols, alignment=Qt.AlignTop)

        scroll.setWidget(container)
        outer.addWidget(scroll)


# ══════════════════════════════════════════════════════════════
# 10. TOP GENES PANEL
# ══════════════════════════════════════════════════════════════

class TopGenesPanel(QWidget):
    def __init__(self, parent_widget):
        super().__init__()
        self._parent_widget = parent_widget
        self._current_chrom = None
        self._tmp_file      = None
        self.setStyleSheet(f"background: {PANEL_BG}; border-left: 1px solid {BORDER_COL};")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        title = QLabel("Top N Genes by Count")
        title.setStyleSheet(
            f"color: {ACCENT}; font-family: monospace; font-size: 13px; font-weight: bold;"
        )
        layout.addWidget(title)

        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(8)

        lbl = QLabel("Top N:")
        lbl.setStyleSheet(LABEL_STYLE)
        ctrl_row.addWidget(lbl)

        self.spinbox = QSpinBox()
        self.spinbox.setMinimum(1)
        self.spinbox.setMaximum(50)
        self.spinbox.setValue(10)
        self.spinbox.setFixedWidth(65)
        self.spinbox.setFixedHeight(32)
        self.spinbox.setStyleSheet(SPINBOX_STYLE)
        ctrl_row.addWidget(self.spinbox)

        self.plot_btn = QPushButton("Plot Top N Genes")
        self.plot_btn.setFixedHeight(32)
        self.plot_btn.setCursor(Qt.PointingHandCursor)
        self.plot_btn.setStyleSheet(BTN_STYLE)
        self.plot_btn.clicked.connect(self._on_plot)
        ctrl_row.addWidget(self.plot_btn)

        self.trackback_btn = QPushButton("🔍 Track Back Relevant Transcripts")
        self.trackback_btn.setFixedHeight(32)
        self.trackback_btn.setCursor(Qt.PointingHandCursor)
        self.trackback_btn.setStyleSheet(BTN_ACCENT_STYLE)
        self.trackback_btn.clicked.connect(self._on_trackback)
        ctrl_row.addWidget(self.trackback_btn)

        ctrl_row.addStretch()
        layout.addLayout(ctrl_row)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet(f"color: {BORDER_COL};")
        layout.addWidget(sep)

        self.web = QWebEngineView()
        self.web.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._show_placeholder("Select a chromosome and press <b>Plot Top N Genes</b>")
        layout.addWidget(self.web)

    def _show_placeholder(self, msg: str):
        self.web.setHtml(
            f"""<html><body style="background:{PANEL_BG};display:flex;
            align-items:center;justify-content:center;height:100vh;margin:0">
            <p style="color:{BORDER_LIGHT};font-family:monospace;font-size:13px;text-align:center">
            {msg}</p></body></html>"""
        )

    def set_chromosome(self, chrom: str):
        self._current_chrom = chrom
        self._show_placeholder(f"Press <b style='color:{ACCENT}'>Plot Top N Genes</b> to visualise")

    def _on_plot(self):
        if self._current_chrom is None:
            return
        html = make_top_genes_html(self._current_chrom, self.spinbox.value())
        if self._tmp_file and os.path.exists(self._tmp_file):
            os.remove(self._tmp_file)
        self._tmp_file = _write_tmp_html(html)
        self.web.load(QUrl.fromLocalFile(self._tmp_file))

    def _on_trackback(self):
        if self._current_chrom is None:
            return
        # Require data_folder and gtf_file to be loaded (steps 1 and 7)
        if not moditrac_analyzer.data_folder:
            from PyQt5.QtWidgets import QMessageBox
            QMessageBox.warning(
                self, "Missing input",
                "Please go back to the launcher and complete step 1\n"
                "(Load Folder — ModiTraC Transcript Analysis)."
            )
            return
        if not moditrac_analyzer.tsv_path:
            from PyQt5.QtWidgets import QMessageBox
            QMessageBox.warning(
                self, "Missing input",
                "Please go back to the launcher and complete step 6\n"
                "(Load TSV File — Control vs Condition)."
            )
            return
        if not moditrac_analyzer.gtf_file:
            from PyQt5.QtWidgets import QMessageBox
            QMessageBox.warning(
                self, "Missing input",
                "Please go back to the launcher and complete step 7\n"
                "(Load GTF File — Gene Annotation)."
            )
            return
        top_n = self.spinbox.value()
        transcripts = get_relevant_transcripts(
            self._current_chrom,
            moditrac_analyzer.gtf_file,
            top_n,
        )
        # Filter to only transcripts that have actual data in the TSV files
        transcripts = filter_transcripts_with_data(transcripts, moditrac_analyzer.data_folder)
        win = TranscriptWindow(transcripts, self._current_chrom, parent=self._parent_widget)
        win.exec_()


# ══════════════════════════════════════════════════════════════
# 11. DETAIL VIEW
# ══════════════════════════════════════════════════════════════

class DetailView(QWidget):
    def __init__(self, on_back):
        super().__init__()
        self.setStyleSheet(f"background: {DARK_BG};")
        self._tmp_volcano = None

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        top_bar = QHBoxLayout()
        back_btn = QPushButton("← Back to chromosomes")
        back_btn.setFixedHeight(34)
        back_btn.setCursor(Qt.PointingHandCursor)
        back_btn.setStyleSheet(BTN_STYLE)
        back_btn.clicked.connect(on_back)
        top_bar.addWidget(back_btn)
        top_bar.addStretch()

        self.summary_lbl = QLabel()
        self.summary_lbl.setStyleSheet(LABEL_STYLE)
        top_bar.addWidget(self.summary_lbl)
        root.addLayout(top_bar)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setStyleSheet(f"QSplitter::handle {{ background: {BORDER_COL}; width: 3px; }}")

        self.volcano_web = QWebEngineView()
        self.volcano_web.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.volcano_web.setMinimumWidth(400)
        splitter.addWidget(self.volcano_web)

        self.genes_panel = TopGenesPanel(parent_widget=self)
        self.genes_panel.setMinimumWidth(340)
        splitter.addWidget(self.genes_panel)

        splitter.setSizes([600, 500])
        root.addWidget(splitter)

    def load_chromosome(self, chrom: str):
        df      = methylation_data[chrom]
        pcol, _, _ = resolve_pval_cols(df)
        _has_d  = pcol in df.columns and "distance" in df.columns
        n_sig   = ((df[pcol] < 0.05) & (df["distance"].abs() >= DIST_THRESH)).sum() if _has_d else 0
        n_hyper = ((df[pcol] < 0.05) & (df["distance"] >=  DIST_THRESH)).sum() if _has_d else 0
        n_hypo  = ((df[pcol] < 0.05) & (df["distance"] <= -DIST_THRESH)).sum() if _has_d else 0

        self.summary_lbl.setText(
            f"{chrom}  |  {len(df)} positions  |  "
            f"<span style='color:{HYPER_COL}'>↑{n_hyper} hyper</span>  "
            f"<span style='color:{HYPO_COL}'>↓{n_hypo} hypo</span>  "
            f"({n_sig} sig. total)"
        )
        self.summary_lbl.setTextFormat(Qt.RichText)

        if self._tmp_volcano and os.path.exists(self._tmp_volcano):
            os.remove(self._tmp_volcano)
        self._tmp_volcano = _write_tmp_html(make_volcano_html(chrom))
        self.volcano_web.load(QUrl.fromLocalFile(self._tmp_volcano))

        self.genes_panel.set_chromosome(chrom)


# ══════════════════════════════════════════════════════════════
# 12. MAIN WINDOW  (chromosome explorer)
# ══════════════════════════════════════════════════════════════

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🧬 Methylation Analysis Viewer")
        self.resize(1400, 860)
        self.setStyleSheet(f"background: {DARK_BG};")

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        header = QWidget()
        header.setFixedHeight(72)
        header.setStyleSheet(f"background: {DARK_BG}; border-bottom: 1px solid {BORDER_COL};")
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(24, 8, 24, 8)

        # Left: title + subtitle stacked
        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title = QLabel("🧬  Methylation Analysis Viewer")
        title.setStyleSheet(
            f"color: {ACCENT}; font-family: monospace; font-size: 18px; font-weight: bold;"
        )
        title_col.addWidget(title)
        subtitle = QLabel(
            "Click any chromosome to explore its profile.  "
            f"<span style='color:{HYPER_COL}'>● Hypermodified</span>  "
            f"<span style='color:{HYPO_COL}'>● Hypomodified</span>"
        )
        subtitle.setTextFormat(Qt.RichText)
        subtitle.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px;")
        title_col.addWidget(subtitle)
        h_layout.addLayout(title_col)
        h_layout.addStretch()

        # Right: back-to-launcher button
        back_launcher_btn = QPushButton("⬅  Back to Pipeline")
        back_launcher_btn.setFixedHeight(36)
        back_launcher_btn.setCursor(Qt.PointingHandCursor)
        back_launcher_btn.setStyleSheet(BTN_STYLE)
        back_launcher_btn.clicked.connect(self._back_to_launcher)
        h_layout.addWidget(back_launcher_btn)

        root.addWidget(header)

        self.grid_view   = GridView(methylation_data, self.show_detail)
        self.detail_view = DetailView(self.show_grid)
        self.detail_view.hide()

        root.addWidget(self.grid_view)
        root.addWidget(self.detail_view)

    def show_detail(self, chrom: str):
        self.grid_view.hide()
        self.detail_view.load_chromosome(chrom)
        self.detail_view.show()

    def show_grid(self):
        self.detail_view.hide()
        self.grid_view.show()

    def _back_to_launcher(self):
        """Show the launcher window again and hide this explorer."""
        # Find the launcher via the QApplication instance
        for widget in QApplication.topLevelWidgets():
            if isinstance(widget, LauncherWindow):
                widget.show()
                break
        self.hide()


# ══════════════════════════════════════════════════════════════
# 13. LAUNCHER WINDOW
# ══════════════════════════════════════════════════════════════

# ── File / folder dialog helpers ───────────────────────────────

_last_dialog_dir = os.path.expanduser("~")


def _folder_dialog(title: str) -> str:
    global _last_dialog_dir
    from PyQt5.QtWidgets import QFileDialog
    path = QFileDialog.getExistingDirectory(None, title, _last_dialog_dir) or ""
    if path:
        _last_dialog_dir = path
    return path


def _file_dialog(title: str, filt: str = "All files (*)") -> str:
    global _last_dialog_dir
    from PyQt5.QtWidgets import QFileDialog
    path, _ = QFileDialog.getOpenFileName(None, title, _last_dialog_dir, filt)
    if path:
        _last_dialog_dir = os.path.dirname(path)
    return path or ""


# ── Launcher button styles ─────────────────────────────────────

_STEP_BTN = f"""
    QPushButton {{
        background: {PANEL_BG}; color: {TEXT_MAIN};
        border: 1px solid {BORDER_COL}; border-radius: 8px;
        padding: 12px 20px; font-family: monospace; font-size: 13px; text-align: left;
    }}
    QPushButton:hover  {{ background: {BORDER_COL}; border-color: {ACCENT}; }}
    QPushButton:disabled {{ color: {BORDER_LIGHT}; border-color: {BORDER_COL}; }}
"""
_STEP_BTN_READY = f"""
    QPushButton {{
        background: #0d2b1a; color: #4ade80;
        border: 1px solid #166534; border-radius: 8px;
        padding: 12px 20px; font-family: monospace; font-size: 13px; text-align: left;
    }}
    QPushButton:hover {{ background: #14532d; }}
"""
_EXPLORE_BTN = f"""
    QPushButton {{
        background: #3b1f6e; color: {TEXT_MAIN};
        border: 1px solid {ACCENT}; border-radius: 8px;
        padding: 14px 20px; font-family: monospace; font-size: 14px; font-weight: bold;
    }}
    QPushButton:hover    {{ background: #4c2a8a; }}
    QPushButton:disabled {{ background: {CARD_BG}; color: {BORDER_LIGHT}; border-color: {BORDER_LIGHT}; }}
"""
_COMBO_STYLE = f"""
    QComboBox {{
        background: {BORDER_COL}; color: {TEXT_MAIN};
        border: 1px solid {BORDER_LIGHT}; border-radius: 6px;
        padding: 4px 10px; font-family: monospace; font-size: 12px;
        min-width: 120px;
    }}
    QComboBox::drop-down {{ border: none; }}
    QComboBox QAbstractItemView {{
        background: {BORDER_COL}; color: {TEXT_MAIN};
        selection-background-color: #3b1f6e;
    }}
"""


class StepRow(QWidget):
    def __init__(self, number: int, label: str, on_click):
        super().__init__()
        self.setStyleSheet("background: transparent;")
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 4, 0, 4)
        row.setSpacing(12)

        badge = QLabel(str(number))
        badge.setFixedSize(28, 28)
        badge.setAlignment(Qt.AlignCenter)
        badge.setStyleSheet(f"""
            background: {BORDER_COL}; color: {ACCENT};
            border: 1px solid {ACCENT}; border-radius: 14px;
            font-family: monospace; font-size: 12px; font-weight: bold;
        """)
        row.addWidget(badge)

        self.btn = QPushButton(label)
        self.btn.setMinimumHeight(48)
        self.btn.setMinimumWidth(400)
        self.btn.setCursor(Qt.PointingHandCursor)
        self.btn.setStyleSheet(_STEP_BTN)
        self.btn.clicked.connect(on_click)
        row.addWidget(self.btn)

        self.status = QLabel("—")
        self.status.setStyleSheet(f"color: {TEXT_MUTED}; font-family: monospace; font-size: 11px;")
        self.status.setMaximumWidth(320)
        self.status.setWordWrap(True)
        row.addWidget(self.status)
        row.addStretch()

    def set_done(self, text: str):
        self.btn.setStyleSheet(_STEP_BTN_READY)
        self.status.setStyleSheet("color: #4ade80; font-family: monospace; font-size: 11px;")
        self.status.setText(f"✓  {text}")

    def set_info(self, text: str):
        self.status.setStyleSheet(f"color: {TEXT_MUTED}; font-family: monospace; font-size: 11px;")
        self.status.setText(text)

    def set_error(self, text: str):
        self.status.setStyleSheet("color: #f87171; font-family: monospace; font-size: 11px;")
        self.status.setText(f"✗  {text}")


class LauncherWindow(QMainWindow):
    """
    Pipeline launcher. Collects all inputs, runs preprocessing, then
    opens the chromosome explorer.

    Pipeline order:
      ── INITIALIZATION ──────────────────────────────────────────
      1. Load Folder — ModiTraC Transcript Analysis (data_folder)
      2. Load Folder — Save Folder (save_folder)
                        → ModiTraCAnalyzer(data_folder, save_folder) auto-init
      3. Preprocess ModiTraC Transcript Analysis
                        → Preprocess_Data(data_folder)
      ── GENOMIC DATA & COMPARISON ───────────────────────────────
      4. Load Folder — ModiTraC Genomic
      5. Load TSV File — Control vs Condition
      ── DIFFERENTIAL ANALYSIS ───────────────────────────────────
      6. Start Preprocessing
                        → Diff_modification_analysis(tsv, model)
                        → Extract_significant_positions()
      ── EXPLORE ─────────────────────────────────────────────────
         Explore Results button
    """

    def __init__(self):
        super().__init__()
        self.setWindowTitle("🧬 ModiTraC Analysis Pipeline")
        self.setMinimumSize(960, 720)
        self.setStyleSheet(f"background: {DARK_BG};")

        # ── State ──────────────────────────────────────────────
        self._data_folder     : str  = ""
        self._save_folder     : str  = ""
        self._db_file_path    : str  = ""
        self._genomic_folder  : str  = ""
        self._tsv_path        : str  = ""
        self._gtf_file_path   : str  = ""
        self._analysis_ready  : bool = False

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(48, 36, 48, 32)
        root.setSpacing(0)

        # ── Header ─────────────────────────────────────────────
        title_lbl = QLabel("🧬  ModiTraC Analysis Pipeline")
        title_lbl.setStyleSheet(
            f"color: {ACCENT}; font-family: monospace; font-size: 22px; font-weight: bold;"
        )
        root.addWidget(title_lbl)

        sub_lbl = QLabel("Configure and preprocess your data before exploring results.")
        sub_lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-family: monospace; font-size: 12px;")
        root.addWidget(sub_lbl)
        root.addSpacing(24)

        def section_lbl(text: str) -> QLabel:
            lbl = QLabel(text)
            lbl.setStyleSheet(
                f"color: #475569; font-family: monospace; font-size: 10px; "
                f"letter-spacing: 2px; margin-top: 14px; margin-bottom: 4px;"
            )
            return lbl

        # ── Section: Initialization ────────────────────────────
        root.addWidget(section_lbl("INITIALIZATION"))

        self.step1 = StepRow(1, "📂  Load Folder — ModiTraC Transcript Analysis",
                             self._load_data_folder)
        root.addWidget(self.step1)

        self.step2 = StepRow(2, "📂  Load Folder — Save Folder",
                             self._load_save_folder)
        root.addWidget(self.step2)

        self.step3 = StepRow(3, "🗄️   Load .db File — Annotation Database",
                             self._load_db_file)
        root.addWidget(self.step3)

        self.step4 = StepRow(4, "🔄  Transcript to Genome Conversion",
                             self._transcript_to_genome)
        root.addWidget(self.step4)

        # ── Section: Genomic + Comparison ─────────────────────
        root.addWidget(section_lbl("GENOMIC DATA & COMPARISON"))

        self.step5 = StepRow(5, "📂  Load Folder — ModiTraC Genomic",
                             self._load_genomic_folder)
        root.addWidget(self.step5)

        self.step6 = StepRow(6, "📄  Load TSV File — Control vs Condition",
                             self._load_tsv)
        root.addWidget(self.step6)

        # ── Section: Differential Analysis ────────────────────
        root.addWidget(section_lbl("DIFFERENTIAL ANALYSIS"))

        model_row = QHBoxLayout()
        model_row.setSpacing(12)
        model_lbl = QLabel("Statistical model:")
        model_lbl.setStyleSheet(LABEL_STYLE)
        model_row.addWidget(model_lbl)

        self.model_combo = QComboBox()
        self.model_combo.addItems(["ttest", "fisher", "logistic"])
        self.model_combo.setStyleSheet(_COMBO_STYLE)
        self.model_combo.setFixedHeight(32)
        model_row.addWidget(self.model_combo)
        model_row.addStretch()
        root.addLayout(model_row)

        # ── Significance variable (p_val vs. p_adj) ────────────
        pvar_row = QHBoxLayout()
        pvar_row.setSpacing(12)
        pvar_lbl = QLabel("Significance variable:")
        pvar_lbl.setStyleSheet(LABEL_STYLE)
        pvar_row.addWidget(pvar_lbl)

        self.pvar_combo = QComboBox()
        self.pvar_combo.addItems(["p_val", "p_adj"])
        self.pvar_combo.setStyleSheet(_COMBO_STYLE)
        self.pvar_combo.setFixedHeight(32)
        pvar_row.addWidget(self.pvar_combo)
        pvar_row.addStretch()
        root.addLayout(pvar_row)

        self.step7 = StepRow(7, "📄  Load GTF File — Gene Annotation",
                             self._load_gtf_file)
        root.addWidget(self.step7)

        self.step8 = StepRow(8, "🔬  Start Preprocessing  (Differential Analysis)",
                             self._run_analysis)
        root.addWidget(self.step8)

        root.addStretch()

        # ── Separator ──────────────────────────────────────────
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet(f"background: {BORDER_COL}; max-height: 1px; margin-top: 12px;")
        root.addWidget(sep)
        root.addSpacing(16)

        # ── Explore button ─────────────────────────────────────
        explore_row = QHBoxLayout()
        explore_row.addStretch()
        self.explore_btn = QPushButton("🔭  Explore Results")
        self.explore_btn.setMinimumHeight(52)
        self.explore_btn.setMinimumWidth(220)
        self.explore_btn.setCursor(Qt.PointingHandCursor)
        self.explore_btn.setStyleSheet(_EXPLORE_BTN)
        self.explore_btn.setEnabled(False)
        self.explore_btn.clicked.connect(self._open_explorer)
        explore_row.addWidget(self.explore_btn)
        root.addLayout(explore_row)

    # ── Step handlers ──────────────────────────────────────────

    def _load_data_folder(self):
        path = _folder_dialog("Select ModiTraC Transcript Analysis Folder (data_folder)")
        if not path:
            return
        self._data_folder = path
        moditrac_analyzer.data_folder = path
        self.step1.set_done(os.path.basename(path) or path)

    def _load_save_folder(self):
        path = _folder_dialog("Select Save Folder (save_folder)")
        if not path:
            return
        self._save_folder = path
        moditrac_analyzer._save_folder_path = path
        self.step2.set_done(os.path.basename(path) or path)


    def _load_db_file(self):
        path = _file_dialog("Select Annotation Database (.db file)",
                            filt="Database files (*.db);;All files (*)")
        if not path:
            return
        self._db_file_path = path
        self.step3.set_done(os.path.basename(path))

    def _transcript_to_genome(self):
        if not self._data_folder:
            self.step4.set_error("Load transcript folder first (step 1)")
            return
        if not self._save_folder:
            self.step4.set_error("Load save folder first (step 2)")
            return
        if not self._db_file_path:
            self.step4.set_error("Load .db file first (step 3)")
            return
        self.step4.set_info("Running Transcript_to_genome_convertion…")
        QApplication.processEvents()
        try:
            moditrac_analyzer.Transcript_to_genome_convertion(
                self._data_folder,
                self._save_folder,
                self._db_file_path,
            )
            self.step4.set_done("Conversion complete")
        except Exception as e:
            self.step4.set_error(str(e))

    def _load_genomic_folder(self):
        path = _folder_dialog("Select ModiTraC Genomic Folder")
        if not path:
            return
        self._genomic_folder = path
        self.step5.set_done(os.path.basename(path) or path)

    def _load_tsv(self):
        path = _file_dialog("Select Control vs Condition file (TSV or CSV)",
                            filt="Tabular files (*.tsv *.csv *.txt);;All files (*)")
        if not path:
            return
        self._tsv_path = path
        moditrac_analyzer.tsv_path = path
        self.step6.set_done(os.path.basename(path))

    def _load_gtf_file(self):
        path = _file_dialog("Select GTF Gene Annotation File",
                            filt="GTF files (*.gtf *.gtf.gz);;All files (*)")
        if not path:
            return
        self._gtf_file_path = path
        moditrac_analyzer.gtf_file = path
        self.step7.set_done(os.path.basename(path))

    def _run_analysis(self):
        missing = []
        if not self._genomic_folder:    missing.append("genomic folder (step 5)")
        if not self._tsv_path:          missing.append("TSV file (step 6)")
        if not self._gtf_file_path:     missing.append("GTF file (step 7)")
        if missing:
            self.step8.set_error("Missing: " + ", ".join(missing))
            return

        import traceback
        global PVAL_MODE
        model = self.model_combo.currentText()
        # Chosen significance variable ("p_val" or "p_adj"), used for all the rest:
        #   - moditrac_analyzer.p_var  → analyzer filtering (Extract_significant_positions,
        #                                Transcript_fisher_test)
        #   - PVAL_MODE               → plots/visualizations (resolve_pval_cols)
        # They must stay in sync, so drive both from the one selection.
        p_var = self.pvar_combo.currentText()
        moditrac_analyzer.p_var = p_var
        PVAL_MODE = p_var
        self.step8.set_info("Running Preprocess_Data…")
        QApplication.processEvents()
        try:
            moditrac_analyzer.Preprocess_Data(self._genomic_folder)

            self.step8.set_info(f"Running Diff_modification_analysis ({model})…")
            QApplication.processEvents()
            moditrac_analyzer.Diff_modification_analysis(self._tsv_path, model)
            # Results stored in moditrac_analyzer.chr_diff_mod
            # dict[chr -> DataFrame] with columns:
            # position, delta_freq, distance, log2FC, statistic, p_val, neg_log_p
            global methylation_data, gene_data
            methylation_data = moditrac_analyzer.chr_diff_mod

            self.step8.set_info("Extracting significant positions…")
            QApplication.processEvents()
            moditrac_analyzer.Extract_significant_positions(p_var)

            self.step8.set_info("Extracting significant genes…")
            QApplication.processEvents()
            moditrac_analyzer.Extract_significant_genes(self._gtf_file_path)
            gene_data = moditrac_analyzer.relevant_genes

            # Save only the significant positions (BED) as single TSV in save_folder.
            # Extract_significant_positions() already filtered these into
            # moditrac_analyzer.chr_diffmod_bed (cols: chrom, start, end, p_value,
            # delta_frequency). methylation_data keeps the full analysis for the plots.
            if self._save_folder and moditrac_analyzer.chr_diffmod_bed:
                self.step8.set_info("Saving significant positions (BED) to TSV…")
                QApplication.processEvents()
                frames = []
                for chrom, df in moditrac_analyzer.chr_diffmod_bed.items():
                    if df is not None and not df.empty:
                        frames.append(df)
                if frames:
                    combined = pd.concat(frames, ignore_index=True)
                    save_path = os.path.join(self._save_folder, "modification_analysis_all_genes_significant.tsv")
                    combined.to_csv(save_path, sep="\t", index=False)
                    print(f"✓ significant positions (BED) saved to {save_path}")
            # Save combined gene_data as single TSV in save_folder
            if self._save_folder and gene_data:
                gene_frames = []
                for chrom, df in gene_data.items():
                    if df is not None and not df.empty:
                        df_copy = df.copy()
                        df_copy.insert(0, "chrm", chrom)
                        gene_frames.append(df_copy)
                if gene_frames:
                    combined_genes = pd.concat(gene_frames, ignore_index=True)
                    gene_save_path = os.path.join(self._save_folder, "gene_data.tsv")
                    combined_genes.to_csv(gene_save_path, sep="\t", index=False)
                    print(f"✓ gene_data saved to {gene_save_path}")

            self._analysis_ready = True
            self.step8.set_done(
                f"Done ({model}) — {len(moditrac_analyzer.chr_diff_mod)} chromosomes"
            )
            self.explore_btn.setEnabled(True)
        except Exception as e:
            full_error = traceback.format_exc()
            print(full_error)
            self.step8.set_error(str(e))

    def _open_explorer(self):
        if not self._analysis_ready:
            return
        self._explorer = MainWindow()
        self._explorer.show()
        self.hide()


# ══════════════════════════════════════════════════════════════
# 14. ENTRY POINT
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    launcher = LauncherWindow()
    launcher.show()
    sys.exit(app.exec_())
