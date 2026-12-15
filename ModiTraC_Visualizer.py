"""
Transcript Modification Viewer
================================
Matches the ModiTraC Analysis Pipeline visual style exactly.

Accepted input formats
----------------------
  .tsv   columns: transcript_name | position_0 | mod_frequency [| mod_label]
  .npz   keys expected:
           - 'matrix'      : float32 array  [N_transcripts, M_positions, n_mods]
           - 'transcripts' : str array      [N_transcripts]   (transcript IDs)
         The n_mods axis is labelled by ModiTraC_modification_labels.txt

Dependencies:
    pip install pandas numpy matplotlib PyQt5

Run:
    python transcript_mod_viewer.py
"""

import sys
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Qt5Agg")

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
import matplotlib.patches as mpatches

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QDialog,
    QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFrame, QSizePolicy, QComboBox, QFileDialog, QCompleter,
)
from PyQt5.QtCore import Qt

# =====================================================================
# 1.  COLOUR / STYLE CONSTANTS  (mirror ModiTraC_analyzer_GUI.py)
# =====================================================================

DARK_BG      = "#0a0a1a"
CARD_BG      = "#111128"
PANEL_BG     = "#141432"
BORDER_COL   = "#252545"
BORDER_LIGHT = "#353560"
ACCENT       = "#a78bfa"
TEXT_MAIN    = "#e2e8f0"
TEXT_MUTED   = "#64748b"
GREEN_OK     = "#4ade80"
RED_ERR      = "#f87171"

# One colour per modification type (cycles if >8)
MOD_PALETTE = [
    "#a78bfa",  # purple   mod 0
    "#f78166",  # coral    mod 1
    "#3fb950",  # green    mod 2
    "#58a6ff",  # blue     mod 3
    "#ffa657",  # orange   mod 4
    "#d2a8ff",  # lavender mod 5
    "#4cc9f0",  # cyan     mod 6
    "#ff4d6d",  # pink     mod 7
]

# ── Button stylesheets ────────────────────────────────────────────────

_STEP_BTN = f"""
    QPushButton {{
        background: {BORDER_COL}; color: {TEXT_MAIN};
        border: 1px solid {BORDER_LIGHT}; border-radius: 8px;
        padding: 12px 20px; font-family: monospace; font-size: 13px; text-align: left;
    }}
    QPushButton:hover  {{ background: {BORDER_LIGHT}; border-color: {ACCENT}; }}
    QPushButton:disabled {{ color: {TEXT_MUTED}; border-color: {BORDER_COL}; }}
"""

_STEP_BTN_READY = f"""
    QPushButton {{
        background: #0d2b1a; color: #4ade80;
        border: 1px solid #166534; border-radius: 8px;
        padding: 12px 20px; font-family: monospace; font-size: 13px; text-align: left;
    }}
    QPushButton:hover {{ background: #14532d; }}
"""

_STEP_BTN_OPTIONAL = f"""
    QPushButton {{
        background: {BORDER_COL}; color: {TEXT_MAIN};
        border: 1px dashed {BORDER_LIGHT}; border-radius: 8px;
        padding: 12px 20px; font-family: monospace; font-size: 13px; text-align: left;
    }}
    QPushButton:hover  {{ background: {BORDER_LIGHT}; border-color: {ACCENT}; }}
"""

_EXPLORE_BTN = f"""
    QPushButton {{
        background: #3b1f6e; color: {TEXT_MAIN};
        border: 1px solid {ACCENT}; border-radius: 8px;
        padding: 14px 20px; font-family: monospace; font-size: 14px; font-weight: bold;
    }}
    QPushButton:hover    {{ background: #4c2a8a; }}
    QPushButton:disabled {{ background: {CARD_BG}; color: {TEXT_MUTED}; border-color: {BORDER_COL}; }}
"""

_COMBO_STYLE = f"""
    QComboBox {{
        background: {BORDER_COL}; color: {TEXT_MAIN};
        border: 1px solid {BORDER_LIGHT}; border-radius: 6px;
        padding: 4px 10px; font-family: monospace; font-size: 12px;
        min-width: 240px;
    }}
    QComboBox::drop-down {{ border: none; }}
    QComboBox QAbstractItemView {{
        background: {BORDER_COL}; color: {TEXT_MAIN};
        selection-background-color: #3b1f6e;
        border: 1px solid {BORDER_LIGHT};
        outline: none;
    }}
    QComboBox QAbstractItemView::item {{ padding: 3px 6px; }}
    QComboBox:editable, QComboBox QLineEdit {{
        background: {BORDER_COL}; color: {TEXT_MAIN};
        border: none; font-family: monospace; font-size: 12px;
    }}
"""


# =====================================================================
# 2.  FILE PARSERS
# =====================================================================

def fasta_id(header: str) -> str:
    """Transcript ID from a FASTA header line (without the leading '>').

    GENCODE headers are pipe-separated with no spaces, e.g.
        ENST00000456328.2|ENSG00000290825.1|-|...|DDX11L2-202|DDX11L2|1657|lncRNA|
    so the whole string survives a plain .split(), which then never matches the
    transcript names in the TSV/NPZ. Take the first whitespace token, then the
    first pipe field -> 'ENST00000456328.2'.
    """
    return header.split()[0].split("|")[0]


def parse_fasta(path: str) -> dict:
    """Return {transcript_id: RNA_sequence} with T -> U substitution.

    Each sequence is also registered under its version-stripped ID
    (ENST00000456328.2 -> ENST00000456328) so it still matches when the
    modification file carries unversioned IDs.
    """
    seqs = {}

    def _store(key, parts):
        seq = "".join(parts).upper().replace("T", "U")
        seqs[key] = seq
        base = key.split(".")[0]
        if base != key:
            seqs.setdefault(base, seq)          # alias, never overwrite a real entry

    current, parts = None, []
    with open(path, "r") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current is not None:
                    _store(current, parts)
                current = fasta_id(line[1:])
                parts = []
            else:
                parts.append(line)
    if current is not None:
        _store(current, parts)
    return seqs


def parse_labels(path: str) -> dict:
    """
    Parse ModiTraC_modification_labels.txt.

    The file is TAB-separated. Accepted layouts:

        index<TAB>name          e.g.   0\tm6A
        name                    e.g.   m6A   (line index used as key)

    Returns {int_index: name_string}.
    """
    label_map = {}
    with open(path, "r") as fh:
        for line_idx, raw in enumerate(fh):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t", 1)          # tab-separated first
            if len(parts) == 1:
                parts = line.split(None, 1)      # fallback: any whitespace
            if len(parts) == 2:
                try:
                    key = int(parts[0])
                    label_map[key] = parts[1].strip()
                    continue
                except ValueError:
                    pass
            # plain list: use enumeration index
            label_map[line_idx] = parts[0].strip()
    return label_map


def parse_tsv(path: str) -> dict:
    """
    Return {transcript: [{pos, freq, mod_idx}, ...]} sorted by position.

    Columns: transcript_name | position_0 | mod_frequency [| mod_label]

    The mod_label column is IGNORED: it stores whatever name was current when the
    prediction ran, which can be stale. Everything is assigned to channel 0 and
    named from ModiTraC_modification_labels.txt instead.
    """
    df = pd.read_csv(path, sep="\t")
    df.columns = [c.strip().lower() for c in df.columns]

    name_col  = next(
        (c for c in df.columns if "transcript" in c or c == "name"),
        df.columns[0]
    )
    pos_col   = next(
        (c for c in df.columns if "pos" in c and "label" not in c),
        df.columns[1]
    )
    freq_col  = next(
        (c for c in df.columns if "freq" in c and "label" not in c),
        df.columns[2]
    )

    cols = [name_col, pos_col, freq_col]

    sub = df[cols].dropna(subset=[name_col, pos_col, freq_col]).copy()
    sub.columns = ["transcript", "pos", "freq"]
    sub["mod_idx"] = 0                       # single channel; name comes from label_map

    sub["pos"]  = sub["pos"].astype(int)
    sub["freq"] = sub["freq"].astype(float)

    result = {}
    for tx, grp in sub.groupby("transcript"):
        result[tx] = (
            grp.sort_values("pos")[["pos", "freq", "mod_idx"]]
            .to_dict("records")
        )
    return result


def parse_npz(path: str) -> dict:
    """
    Load a .npz file produced by ModiTraC.

    Expected keys
    -------------
    'results'  float array  [N_transcripts, M_positions, n_mods]
    'headers'  str   array  [N_transcripts]

    headers[i] is the transcript ID for matrix row i — must match
    a sequence ID in the reference FASTA.
    The n_mods axis index is resolved to a name via label_map.

    Returns {transcript_id: [{pos, freq, mod_idx}, ...]}
    Only positions with at least one non-zero value across mods are stored.
    """
    data = np.load(path, allow_pickle=True)

    matrix      = data["results"]       # shape (N, M, n_mods)
    transcripts = data["headers"]       # shape (N,)

    N, M, n_mods = matrix.shape
    result = {}

    for t_idx, tx_id in enumerate(transcripts):
        tx_id = str(tx_id)
        records = []
        for pos in range(M):
            for mod_idx in range(n_mods):
                freq = float(matrix[t_idx, pos, mod_idx])
                if freq > 0:
                    records.append({
                        "pos":     pos,
                        "freq":    freq,
                        "mod_idx": mod_idx,
                    })
        if records:
            result[tx_id] = sorted(records, key=lambda r: (r["mod_idx"], r["pos"]))

    return result


# =====================================================================
# 3.  STEP ROW WIDGET
# =====================================================================

class StepRow(QWidget):
    def __init__(self, number: int, label: str, on_click,
                 optional: bool = False):
        super().__init__()
        self.setStyleSheet("background: transparent;")
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 4, 0, 4)
        row.setSpacing(12)

        badge = QLabel(str(number))
        badge.setFixedSize(28, 28)
        badge.setAlignment(Qt.AlignCenter)
        badge.setStyleSheet(f"""
            background: #1e293b; color: {ACCENT};
            border: 1px solid {ACCENT}; border-radius: 14px;
            font-family: monospace; font-size: 12px; font-weight: bold;
        """)
        row.addWidget(badge)

        self.btn = QPushButton(label)
        self.btn.setMinimumHeight(48)
        self.btn.setMinimumWidth(400)
        self.btn.setCursor(Qt.PointingHandCursor)
        self.btn.setStyleSheet(
            _STEP_BTN_OPTIONAL if optional else _STEP_BTN
        )
        self.btn.clicked.connect(on_click)
        row.addWidget(self.btn)

        self.status = QLabel("---")
        self.status.setStyleSheet(
            f"color: {TEXT_MUTED}; font-family: monospace; font-size: 11px;"
        )
        self.status.setMaximumWidth(360)
        self.status.setWordWrap(True)
        row.addWidget(self.status)
        row.addStretch()

    def set_done(self, text: str):
        self.btn.setStyleSheet(_STEP_BTN_READY)
        self.status.setStyleSheet(
            f"color: {GREEN_OK}; font-family: monospace; font-size: 11px;"
        )
        self.status.setText(f"checkmark  {text}")

    def set_info(self, text: str):
        self.status.setStyleSheet(
            f"color: {TEXT_MUTED}; font-family: monospace; font-size: 11px;"
        )
        self.status.setText(text)

    def set_error(self, text: str):
        self.status.setStyleSheet(
            f"color: {RED_ERR}; font-family: monospace; font-size: 11px;"
        )
        self.status.setText(f"error  {text}")


# =====================================================================
# 4.  PLOT WINDOW
# =====================================================================

class PlotWindow(QDialog):
    def __init__(self, mod_data: dict, ref_data: dict,
                 label_map: dict, parent=None):
        """
        mod_data  : {transcript: [{pos, freq, mod_idx}, ...]}
        ref_data  : {transcript: RNA_sequence_string}
        label_map : {int_mod_idx: display_name}   (may be empty)
        """
        super().__init__(parent)
        self.mod_data  = mod_data
        self.ref_data  = ref_data
        self.label_map = label_map

        self.setWindowTitle("Transcript Modification Profile")
        self.resize(1100, 680)
        self.setStyleSheet(f"background: {DARK_BG};")

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 12)
        root.setSpacing(10)

        # ---- Header bar ----------------------------------------
        header = QWidget()
        header.setFixedHeight(52)
        header.setStyleSheet(
            f"background: {DARK_BG}; border-bottom: 1px solid {BORDER_COL};"
        )
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(4, 0, 4, 8)

        title = QLabel("Modification Frequency Profile")
        title.setStyleSheet(
            f"color: {ACCENT}; font-family: monospace; "
            f"font-size: 15px; font-weight: bold;"
        )
        h_lay.addWidget(title)
        h_lay.addStretch()

        sel_lbl = QLabel("TRANSCRIPT:")
        sel_lbl.setStyleSheet(
            f"color: {TEXT_MUTED}; font-family: monospace; "
            f"font-size: 11px; letter-spacing: 1px;"
        )
        h_lay.addWidget(sel_lbl)

        self.combo = QComboBox()
        self.combo.setStyleSheet(_COMBO_STYLE)
        self.combo.addItem("-- select transcript --", None)

        # plain names, no "[no ref]" tag; sequences are optional per transcript
        for k in sorted(mod_data):
            self.combo.addItem(k, k)

        # typeable + scrollable, for references with thousands of transcripts
        self.combo.setMaxVisibleItems(25)
        self.combo.setEditable(True)
        self.combo.setInsertPolicy(QComboBox.NoInsert)
        self.combo.lineEdit().setPlaceholderText("type to search a transcript...")
        completer = self.combo.completer()
        completer.setCompletionMode(QCompleter.PopupCompletion)
        completer.setFilterMode(Qt.MatchContains)      # match anywhere, not just prefix
        completer.setCaseSensitivity(Qt.CaseInsensitive)

        self.combo.currentIndexChanged.connect(self._render)
        h_lay.addWidget(self.combo)
        root.addWidget(header)

        # ---- Matplotlib canvas ---------------------------------
        self.figure = Figure(facecolor=DARK_BG)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        toolbar = NavigationToolbar(self.canvas, self)
        toolbar.setStyleSheet(
            f"background: {PANEL_BG}; color: {TEXT_MUTED}; border: none; "
            f"font-family: monospace; font-size: 11px;"
        )
        root.addWidget(toolbar)
        root.addWidget(self.canvas)

        # ---- Stats row -----------------------------------------
        stats_frame = QFrame()
        stats_frame.setStyleSheet(
            f"background: {PANEL_BG}; border: 1px solid {BORDER_COL}; "
            f"border-radius: 6px;"
        )
        stats_h = QHBoxLayout(stats_frame)
        stats_h.setContentsMargins(14, 6, 14, 6)
        stats_h.setSpacing(0)

        self._stat_sites  = self._make_stat("Sites",      "---")
        self._stat_max    = self._make_stat("Max freq",   "---")
        self._stat_mean   = self._make_stat("Mean freq",  "---")
        self._stat_seqlen = self._make_stat("Seq length", "---")
        self._stat_mods   = self._make_stat("Mod types",  "---")

        for lbl in (self._stat_sites, self._stat_max, self._stat_mean,
                    self._stat_seqlen, self._stat_mods):
            stats_h.addWidget(lbl)
            vsep = QFrame()
            vsep.setFrameShape(QFrame.VLine)
            vsep.setFixedWidth(1)
            vsep.setStyleSheet(f"background: {BORDER_COL}; margin: 0 16px;")
            stats_h.addWidget(vsep)

        item = stats_h.takeAt(stats_h.count() - 1)
        if item and item.widget():
            item.widget().deleteLater()

        stats_h.addStretch()
        root.addWidget(stats_frame)

        self._draw_placeholder()

        # only one transcript in the file -> select it straight away
        if len(mod_data) == 1:
            self.combo.setCurrentIndex(1)

    # ---- Helpers -----------------------------------------------

    def _make_stat(self, key: str, val: str) -> QLabel:
        lbl = QLabel()
        lbl.setTextFormat(Qt.RichText)
        lbl.setStyleSheet("font-family: monospace; font-size: 11px;")
        lbl.setProperty("key", key)
        self._set_stat(lbl, val)
        return lbl

    @staticmethod
    def _set_stat(lbl: QLabel, val: str):
        key = lbl.property("key")
        lbl.setText(
            f"<span style='color:{TEXT_MUTED}'>{key}: </span>"
            f"<span style='color:{ACCENT}'>{val}</span>"
        )

    def _mod_name(self, mod_idx) -> str:
        # mod_idx is an int channel for both .tsv and .npz; the name always comes
        # from ModiTraC_modification_labels.txt.
        if isinstance(mod_idx, str):
            return mod_idx                      # defensive, not produced any more
        if self.label_map and mod_idx in self.label_map:
            return self.label_map[mod_idx]
        return f"mod_{mod_idx}"

    def _draw_placeholder(self):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.set_facecolor(DARK_BG)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(
            0.5, 0.5,
            "Select a transcript to view its modification profile",
            ha="center", va="center",
            color="#334155", fontsize=13, fontfamily="monospace",
            transform=ax.transAxes,
        )
        self.canvas.draw()

    # ---- Render ------------------------------------------------

    def _render(self):
        transcript = self.combo.currentData()
        if not transcript:
            self._draw_placeholder()
            return

        records = self.mod_data.get(transcript, [])
        seq     = self.ref_data.get(transcript, None)

        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.set_facecolor(PANEL_BG)
        ax.figure.patch.set_facecolor(DARK_BG)
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER_COL)
        ax.tick_params(colors=TEXT_MUTED, labelsize=7)
        ax.xaxis.label.set_color(TEXT_MUTED)
        ax.yaxis.label.set_color(TEXT_MUTED)

        if not records:
            ax.text(
                0.5, 0.5, f"No data found for {transcript}",
                ha="center", va="center",
                color=TEXT_MUTED, fontfamily="monospace",
                transform=ax.transAxes,
            )
            self.canvas.draw()
            return

        # ── Sequence / array length ──────────────────────────────
        if seq:
            seq_len = len(seq)
        else:
            seq_len = min(max(r["pos"] for r in records) + 1, 25000)

        valid = [r for r in records if 0 <= r["pos"] < seq_len]

        # ── Group by mod_idx ─────────────────────────────────────
        groups: dict = {}
        for r in valid:
            groups.setdefault(r["mod_idx"], []).append(r)

        sorted_mods = sorted(groups.keys())

        # ── One trace per modification ───────────────────────────
        legend_patches = []
        envelope       = np.zeros(seq_len)

        for plot_idx, mod_idx in enumerate(sorted_mods):
            color    = MOD_PALETTE[plot_idx % len(MOD_PALETTE)]
            name     = self._mod_name(mod_idx)
            g_recs   = groups[mod_idx]

            signal = np.zeros(seq_len)
            for r in g_recs:
                signal[r["pos"]] = r["freq"]
            envelope = np.maximum(envelope, signal)

            x = np.arange(seq_len)
            ax.plot(x, signal,
                    color=color, linewidth=1.0, zorder=3, alpha=0.9)
            ax.fill_between(x, signal,
                            color=color, alpha=0.18, zorder=2)

            meas_x = [r["pos"]  for r in g_recs]
            meas_y = [r["freq"] for r in g_recs]
            ax.vlines(meas_x, 0, meas_y,
                      color=color, linewidth=0.7, alpha=0.5, zorder=4)
            ax.scatter(meas_x, meas_y,
                       color=color, s=14, zorder=5, linewidths=0)

            legend_patches.append(mpatches.Patch(color=color, label=name))

        # ── X-axis: all nucleotide letters, vertical ─────────────
        tick_positions = list(range(seq_len))
        tick_labels    = list(seq) if seq else [str(i) for i in tick_positions]

        ax.set_xticks(tick_positions)
        ax.set_xticklabels(
            tick_labels,
            rotation=90,
            fontsize=7,
            fontfamily="monospace",
            color=TEXT_MUTED,
            ha="center",
            va="top",
        )
        ax.tick_params(axis="x", pad=2)
        self.figure.subplots_adjust(bottom=0.12)

        ax.set_xlim(-0.5, seq_len - 0.5)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Reference position  (nucleotide)",
                      fontsize=9, color=TEXT_MUTED)
        ax.set_ylabel(
            "  /  ".join(self._mod_name(m) for m in sorted_mods) + "  frequency",
            fontsize=10, color=TEXT_MUTED,
        )
        ax.set_title(
            f"{transcript}  --  modification profile",
            fontsize=11, color=TEXT_MAIN, pad=10, fontfamily="monospace",
        )
        ax.grid(axis="y", color=BORDER_COL, linewidth=0.5, alpha=0.8)
        ax.grid(axis="x", color=BORDER_COL, linewidth=0.3, alpha=0.4)

        ax.legend(
            handles=legend_patches,
            loc="upper right",
            framealpha=0.4,
            facecolor=PANEL_BG,
            edgecolor=BORDER_COL,
            labelcolor="white",
            fontsize=9,
            title="Modification",
            title_fontsize=9,
        )

        self.canvas.draw()

        # ── Stats ────────────────────────────────────────────────
        n_sites   = len(valid)
        max_freq  = envelope.max()
        mean_freq = (envelope[envelope > 0].mean()
                     if (envelope > 0).any() else 0.0)

        self._set_stat(self._stat_sites,  str(n_sites))
        self._set_stat(self._stat_max,    f"{max_freq:.4f}")
        self._set_stat(self._stat_mean,   f"{mean_freq:.4f}")
        self._set_stat(self._stat_seqlen, f"{seq_len} nt")
        self._set_stat(self._stat_mods,
                       "  ".join(self._mod_name(m) for m in sorted_mods))


# =====================================================================
# 5.  LAUNCHER
# =====================================================================

def _section_label(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setStyleSheet(
        f"color: #475569; font-family: monospace; font-size: 10px; "
        f"letter-spacing: 2px; margin-top: 14px; margin-bottom: 4px;"
    )
    return lbl


class LauncherWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Transcript Mod Viewer")
        self.setMinimumSize(820, 540)
        self.setStyleSheet(f"background: {DARK_BG};")

        self._mod_data  = None    # unified {transcript: [{pos,freq,mod_idx},...]}
        self._ref_data  = None    # {transcript: RNA_seq}
        self._label_map = {}      # {int: name} — optional for .tsv, needed for .npz
        self._source_type = None  # "tsv" or "npz"
        self._last_dir  = os.path.expanduser("~")  # remember last browsed folder

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(48, 36, 48, 32)
        root.setSpacing(0)

        # ---- Header --------------------------------------------
        title_lbl = QLabel("Transcript Modification Viewer")
        title_lbl.setStyleSheet(
            f"color: {ACCENT}; font-family: monospace; "
            f"font-size: 22px; font-weight: bold;"
        )
        root.addWidget(title_lbl)

        sub_lbl = QLabel(
            "Load your modification data (.tsv or .npz) and a reference FASTA "
            "to explore modification profiles."
        )
        sub_lbl.setStyleSheet(
            f"color: {TEXT_MUTED}; font-family: monospace; font-size: 12px;"
        )
        sub_lbl.setWordWrap(True)
        root.addWidget(sub_lbl)
        root.addSpacing(24)

        # ---- Section: Input data --------------------------------
        root.addWidget(_section_label("INPUT DATA"))

        self.step1 = StepRow(
            1,
            "Load Modification Data  (.tsv  or  .npz)",
            self._load_data,
        )
        root.addWidget(self.step1)

        # step 1 hint
        hint1 = QLabel(
            "  .tsv  columns: transcript_name | position_0 | mod_frequency [| mod_label]\n"
            "  .npz  keys:    'results' [N_transcripts, M_positions, n_mods]  +  'headers' [N]"
        )
        hint1.setStyleSheet(
            f"color: #334155; font-family: monospace; font-size: 10px; "
            f"margin-left: 52px; margin-bottom: 6px; line-height: 160%;"
        )
        root.addWidget(hint1)

        self.step2 = StepRow(2, "Load Reference FASTA", self._load_ref)
        root.addWidget(self.step2)

        self.step3 = StepRow(
            3,
            "Load Modification Labels  (ModiTraC_modification_labels.txt)",
            self._load_labels,
            optional=True,
        )
        root.addWidget(self.step3)

        # step 3 hint
        hint3 = QLabel(
            "  required for .npz  (maps n_mod axis index -> name)  |  "
            "optional for .tsv  (mod_label column already present)"
        )
        hint3.setStyleSheet(
            f"color: #334155; font-family: monospace; font-size: 10px; "
            f"margin-left: 52px; margin-bottom: 4px;"
        )
        root.addWidget(hint3)

        root.addStretch()

        # ---- Separator -----------------------------------------
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet(
            f"background: {BORDER_COL}; max-height: 1px; margin-top: 12px;"
        )
        root.addWidget(sep)
        root.addSpacing(16)

        # ---- Visualize button ----------------------------------
        explore_row = QHBoxLayout()
        explore_row.addStretch()

        self.explore_btn = QPushButton("Open Visualization")
        self.explore_btn.setMinimumHeight(52)
        self.explore_btn.setMinimumWidth(220)
        self.explore_btn.setCursor(Qt.PointingHandCursor)
        self.explore_btn.setStyleSheet(_EXPLORE_BTN)
        self.explore_btn.setEnabled(False)
        self.explore_btn.clicked.connect(self._open_plot)
        explore_row.addWidget(self.explore_btn)
        root.addLayout(explore_row)

    # ---- File loaders ------------------------------------------

    def _load_data(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Modification Data file",
            self._last_dir,
            "Data files (*.tsv *.npz *.txt);;TSV files (*.tsv);;NPZ files (*.npz);;All files (*)",
        )
        if not path:
            return
        self._last_dir = os.path.dirname(path)
        try:
            ext = os.path.splitext(path)[1].lower()
            if ext == ".npz":
                self._mod_data    = parse_npz(path)
                self._source_type = "npz"
                n_tx = len(self._mod_data)
                # figure out n_mods from data
                all_mods = set()
                for recs in self._mod_data.values():
                    for r in recs:
                        all_mods.add(r["mod_idx"])
                n_mods = len(all_mods)
                self.step1.set_done(
                    f"{os.path.basename(path)}  [.npz]  --  "
                    f"{n_tx} transcript(s),  {n_mods} mod channel(s)"
                )
            else:
                self._mod_data    = parse_tsv(path)
                self._source_type = "tsv"
                n_rec = sum(len(v) for v in self._mod_data.values())
                self.step1.set_done(
                    f"{os.path.basename(path)}  [.tsv]  --  "
                    f"{n_rec} records, {len(self._mod_data)} transcript(s)"
                )
            self._check_ready()
        except Exception as e:
            self.step1.set_error(str(e))

    def _load_ref(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Reference FASTA file",
            self._last_dir,
            "FASTA files (*.fa *.fasta *.fna *.txt);;All files (*)",
        )
        if not path:
            return
        self._last_dir = os.path.dirname(path)
        try:
            self._ref_data = parse_fasta(path)
            self.step2.set_done(
                f"{os.path.basename(path)}  --  "
                f"{len(self._ref_data)} sequence(s)  [T->U applied]"
            )
            self._check_ready()
        except Exception as e:
            self.step2.set_error(str(e))

    def _load_labels(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Modification Labels file",
            self._last_dir,
            "Text files (*.txt);;All files (*)",
        )
        if not path:
            return
        self._last_dir = os.path.dirname(path)
        try:
            self._label_map = parse_labels(path)
            names = list(self._label_map.values())
            self.step3.set_done(
                f"{os.path.basename(path)}  --  "
                f"{len(names)} label(s):  {',  '.join(names)}"
            )
        except Exception as e:
            self.step3.set_error(str(e))

    def _check_ready(self):
        # data + FASTA required; labels optional (but needed for .npz to be meaningful)
        self.explore_btn.setEnabled(
            bool(self._mod_data and self._ref_data)
        )

    def _open_plot(self):
        self._plot_win = PlotWindow(
            self._mod_data,
            self._ref_data,
            self._label_map,
            parent=self,
        )
        self._plot_win.show()


# =====================================================================
# 6.  ENTRY POINT
# =====================================================================

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    launcher = LauncherWindow()
    launcher.show()
    sys.exit(app.exec_())
