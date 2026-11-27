"""Shared figure style for the paper: colours, hatches and matplotlib settings.

Two themes: "minimal" for some appendix figures and "paper" for the rest. The paper theme fixes the meaning of each colour (Okabe-Ito):
  language group  English #0072B2 diamond, African #D55E00 circle (GROUP);
  confidence      token probability #000000 solid square, verbalised #CC79A7 dashed
                  triangle, self-consistency #009E73 dotted X (SIGNAL).
Blue and vermillion mean English and African only. Other categories use greys, line styles
and hatches, with #56B4E9 or #E69F00 only when needed (NEUTRAL). Each paper figure is drawn
at its printed width (PRINT_WIDTH), so font sizes in points are the printed sizes: ticks
7 pt, axis labels and legends 8 pt.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

# Non-colour encoding so hue never carries a distinction alone. Hatch lines take the bar's
# edge colour (white over the fill), kept thin by hatch.linewidth.
HATCH = {
    "eng": "", "afr": "////",
    "before": "////", "after": "",     # recalibration before/after
    2: "", 1: "////", 0: "xxx",        # Joshi resource tier
}

# Qwen2.5 scale ladder in parameter-count order, with sizes in billions.
LADDER = ["Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct",
          "Qwen2.5-7B-Instruct", "Qwen2.5-14B-Instruct", "Qwen2.5-32B-Instruct-AWQ"]


def family_of(model: str) -> str:
    if model.startswith("Qwen2.5"):
        return "Qwen2.5"
    if model.startswith("Qwen3"):
        return "Qwen3"
    if model.startswith("Llama") or "llama" in model.lower():
        return "Llama"
    if model.startswith("gemma"):
        return "gemma"
    if "aya" in model.lower():
        return "aya"
    return "other"


MINIMAL = {
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#E6E6E6",
    "grid.linewidth": 0.6,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 160,
    "savefig.dpi": 300,
    "lines.linewidth": 1.6,
    "hatch.linewidth": 0.6,
}

PAPER = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": True,
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.titleweight": "normal",
    "axes.labelsize": 8,
    "legend.fontsize": 8,
    "legend.title_fontsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "axes.labelpad": 2.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#E6E6E6",
    "grid.linewidth": 0.5,
    "axes.linewidth": 0.6,
    "legend.frameon": False,
    "legend.handlelength": 2.0,
    "legend.borderaxespad": 0.3,
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
    "hatch.linewidth": 0.6,
    "figure.dpi": 160,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,      # embed TrueType text (not Type 3)
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.02,
    "figure.constrained_layout.w_pad": 0.02,
}

# Printed widths in inches for the ACL two-column template: \columnwidth = 219.1 pt,
# \textwidth = 455.2 pt. A figure drawn at these widths and included at the same width
# prints its fonts at their nominal point size.
PRINT_WIDTH = {"column": 219.1 / 72.27, "full": 455.2 / 72.27}

ENGLISH, AFRICAN = "#0072B2", "#D55E00"
GROUP = {
    "eng": {"color": ENGLISH, "marker": "D", "label": "English"},
    "afr": {"color": AFRICAN, "marker": "o", "label": "African"},
}
SIGNAL = {
    "tp": {"color": "#000000", "ls": "-", "marker": "s", "label": "token probability"},
    "vb": {"color": "#CC79A7", "ls": "--", "marker": "^", "label": "verbalised"},
    "sc": {"color": "#009E73", "ls": ":", "marker": "X", "label": "self-consistency"},
}
# Neutral colours for every other category (families, reference sets, before/after).
NEUTRAL = {"dark": "#333333", "mid": "#777777", "light": "#BBBBBB", "faint": "#E6E6E6",
           "sky": "#56B4E9", "orange": "#E69F00"}

# Model names exactly as in the paper's tables.
MODEL_NAME = {
    "Llama-3.1-8B-Instruct": "Llama-3.1-8B", "Qwen2.5-1.5B-Instruct": "Qwen2.5-1.5B",
    "Qwen2.5-3B-Instruct": "Qwen2.5-3B", "Qwen2.5-7B-Instruct": "Qwen2.5-7B",
    "Qwen2.5-14B-Instruct": "Qwen2.5-14B", "Qwen2.5-32B-Instruct-AWQ": "Qwen2.5-32B",
    "Qwen2.5-32B-Instruct-A": "Qwen2.5-32B", "Qwen3-32B-AWQ": "Qwen3-32B",
    "Qwen3-8B": "Qwen3-8B", "aya-expanse-8b": "Aya-Expanse-8B", "gemma-2-9b-it": "Gemma-2-9B",
}
# Language names as in tab:langs.
LANG_NAME = {"eng": "English", "amh": "Amharic", "ewe": "Ewe", "hau": "Hausa", "ibo": "Igbo",
             "kin": "Kinyarwanda", "lin": "Lingala", "lug": "Luganda", "orm": "Oromo",
             "sna": "chiShona", "sot": "Sesotho", "swa": "Swahili", "twi": "Twi",
             "wol": "Wolof", "xho": "isiXhosa", "yor": "Yoruba", "zul": "isiZulu"}

MINUS = "\u2212"


def fmt_num(value: float, decimals: int, signed: bool = False) -> str:
    """Format a printed value with a true minus sign and never a signed zero ("-0.00")."""
    text = f"{value:+.{decimals}f}" if signed else f"{value:.{decimals}f}"
    if float(text) == 0.0:
        text = f"{0.0:.{decimals}f}"
    return text.replace("-", MINUS)


def panel_label(ax, letter: str, **kw):
    """Bold "(a)" panel tag at the top left of an axes."""
    ax.set_title(f"({letter})", loc="left", fontweight="bold", fontsize=8, pad=3, **kw)


def save_figure(fig, stem, exts=("pdf", "png")):
    """Save at the drawn size (no tight bounding box), so the PDF width is the print width."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in exts:
        kw = {"metadata": {"CreationDate": None}} if ext == "pdf" else {"dpi": 300}
        fig.savefig(stem.with_suffix(f".{ext}"), **kw)
    return stem.with_suffix(f".{exts[0]}")


THEMES = {"minimal": MINIMAL, "paper": PAPER}


def apply_theme(theme: str = "minimal"):
    """Reset matplotlib to its defaults and apply one of THEMES."""
    if theme not in THEMES:
        raise ValueError(f"unknown theme {theme!r}")
    mpl.rcParams.update(mpl.rcParamsDefault)
    mpl.rcParams.update(THEMES[theme])
