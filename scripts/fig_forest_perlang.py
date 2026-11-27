#!/usr/bin/env python3
"""Per-language matched-difficulty forest plot (appendix companion to fig_forest.py).

For each of the 16 African languages, the contrast against English matched to that language's
accuracy, pooled over the ten AfriMMLU models (id-clustered bootstrap, 95% CI). Reads
results/analysis/matched_boot_perlang_afrimmlu_tp.txt; writes paper/figures/forest_perlang.pdf.
"""
from __future__ import annotations

import re

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator

from scripts.fig_style import LANG_NAME, PRINT_WIDTH, SIGNAL, apply_theme, panel_label, save_figure

TP = SIGNAL["tp"]   # token probability: black, solid, square
SRC = "results/analysis/matched_boot_perlang_afrimmlu_tp.txt"
LANG = re.compile(r"^## ===== lang=(\w+) =====")
POOLED = re.compile(
    r"^\s{2}POOLED\s+AUROC d=([+-]\d+\.\d+) \[([+-]\d+\.\d+),([+-]\d+\.\d+)\].*?"
    r"\|\s+ECE d=([+-]\d+\.\d+) \[([+-]\d+\.\d+),([+-]\d+\.\d+)\]")


def load():
    out, cur = {}, None
    with open(SRC) as f:
        for line in f:
            m = LANG.match(line)
            if m:
                cur = m.group(1)
            p = POOLED.match(line)
            if p and cur:
                out[cur] = tuple(float(p.group(i)) for i in range(1, 7))
    return dict(sorted(out.items(), key=lambda kv: LANG_NAME[kv[0]]))


def draw(ax, data, i0, margin, xlab, adverse_right, xticks):
    ax.axvspan(-margin, margin, color="#EDEDED", zorder=0)
    ax.axvline(0, color="#888", lw=0.7, zorder=1)
    ys, labels = [], []
    for y, (code, v) in enumerate(data.items()):
        yy = -y
        d, lo, hi = v[i0], v[i0 + 1], v[i0 + 2]
        solid = lo > 0 or hi < 0
        ax.plot([lo, hi], [yy, yy], color=TP["color"], ls=TP["ls"], lw=1.1, zorder=3)
        ax.plot(d, yy, TP["marker"], ms=3.6, color=TP["color"] if solid else "white",
                mec=TP["color"], mew=0.8, zorder=4)
        ys.append(yy); labels.append(LANG_NAME[code])
    ax.set_ylim(min(ys) - 0.7, 0.7)
    ax.set_yticks(ys); ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_locator(FixedLocator(xticks))
    ax.set_xlabel(xlab)
    xa, ha = (0.99, "right") if adverse_right else (0.09, "left")
    arrow = "adverse $\\rightarrow$" if adverse_right else "$\\leftarrow$ adverse"
    ax.text(xa, 1.0, arrow, transform=ax.transAxes, fontsize=7, ha=ha, va="bottom", color="#777")


def main():
    apply_theme("paper")
    data = load()
    assert len(data) == 16, f"expected 16 languages, got {len(data)}"
    # Printed at 0.9\textwidth, so drawn at that width.
    fig, axes = plt.subplots(1, 2, figsize=(0.9 * PRINT_WIDTH["full"], 3.0), sharey=True)
    draw(axes[0], data, 3, 0.05, r"$\Delta$ECE, this language $-$ selected English",
         adverse_right=True, xticks=[-0.12, -0.08, -0.04, 0.0, 0.04])
    draw(axes[1], data, 0, 0.03, r"$\Delta$AUROC, this language $-$ selected English",
         adverse_right=False, xticks=[-0.025, 0.0, 0.025, 0.05, 0.075])
    panel_label(axes[0], "a"); panel_label(axes[1], "b")
    save_figure(fig, "paper/figures/preview/forest_perlang")
    save_figure(fig, "paper/figures/forest_perlang", exts=("pdf",))
    plt.close(fig)
    print("wrote paper/figures/preview/forest_perlang.png and paper/figures/forest_perlang.pdf")


if __name__ == "__main__":
    main()
