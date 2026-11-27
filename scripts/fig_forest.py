#!/usr/bin/env python3
"""Forest plots of the matched-difficulty contrasts (per-model deltas with 95% CIs).

Parses the matched_boot_*.txt and matched_sc_afrimmlu.txt reports in results/analysis/ and
writes paper/figures/forest.pdf (calibration and discrimination, appendix) and
paper/figures/forest_ece.pdf (calibration only, body), plus previews in paper/figures/preview/.
"""
from __future__ import annotations

import re

import matplotlib.pyplot as plt

from scripts.fig_style import MODEL_NAME, PRINT_WIDTH, SIGNAL, apply_theme, panel_label, save_figure

ROW = re.compile(
    r"^\s{2}(.+?)\s+AUROC d=([+-]\d+\.\d+) \[([+-]\d+\.\d+),([+-]\d+\.\d+)\].*?"
    r"\|\s+ECE d=([+-]\d+\.\d+) \[([+-]\d+\.\d+),([+-]\d+\.\d+)\]")
POOLED = re.compile(
    r"^\s{2}POOLED\s+AUROC d=([+-]\d+\.\d+) \[([+-]\d+\.\d+),([+-]\d+\.\d+)\].*?"
    r"\|\s+ECE d=([+-]\d+\.\d+) \[([+-]\d+\.\d+),([+-]\d+\.\d+)\]")
ORDER = ["Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B", "Qwen2.5-14B", "Qwen2.5-32B",
         "Qwen3-8B", "Qwen3-32B", "Llama-3.1-8B", "Gemma-2-9B", "Aya-Expanse-8B"]


def load(path):
    rows, pooled = {}, None
    with open(path) as f:
        for line in f:
            m = ROW.match(line)
            if m and "POOLED" not in line:
                raw = m.group(1).strip()
                rows[MODEL_NAME.get(raw, raw)] = tuple(float(m.group(i)) for i in range(2, 8))
            p = POOLED.match(line)
            if p:
                pooled = tuple(float(p.group(i)) for i in range(1, 7))
    ordered = [(n, rows[n]) for n in ORDER if n in rows]
    assert pooled is not None and ordered, path
    return ordered, pooled


def draw(ax, groups, metric, margin, xlab, adverse_right, label_fs=7.0, xticks=None):
    """metric selects AUROC (tuple slots 0-2) or ECE (slots 3-5). Each block takes its
    signal's colour and marker from SIGNAL; intervals are solid lines. Solid markers mean the
    95% CI excludes zero; the pooled row has a larger marker with a black edge."""
    i0 = 0 if metric == "auroc" else 3
    y, ylab = 0.0, []
    ax.axvspan(-margin, margin, color="#EDEDED", zorder=0)
    ax.axvline(0, color="#888", lw=0.7, zorder=1)

    def point(xd, lo, hi, yy, sig, size, big=False):
        ax.plot([lo, hi], [yy, yy], color=sig["color"], ls="-", lw=1.1, zorder=3)
        solid = lo > 0 or hi < 0
        ax.plot(xd, yy, sig["marker"], ms=size, zorder=5 if big else 4,
                color=sig["color"] if solid else "white",
                mec="black" if big else sig["color"], mew=0.7 if big else 0.8)

    for title, sig, rows, pooled in groups:
        y -= 1.0
        ylab.append((y, title, True))
        for name, v in rows:
            y -= 1.0
            point(v[i0], v[i0 + 1], v[i0 + 2], y, sig, 3.6)
            ylab.append((y, name, False))
        y -= 1.0
        point(pooled[i0], pooled[i0 + 1], pooled[i0 + 2], y, sig, 5.0, big=True)
        ylab.append((y, "pooled", False))
        y -= 0.6
    ax.set_ylim(y - 0.4, 0.4)
    ax.set_yticks([p for p, _, _ in ylab])
    ax.set_yticklabels([t for _, t, _ in ylab], fontsize=label_fs)
    for tick, (_, _, bold) in zip(ax.get_yticklabels(), ylab):
        if bold:
            tick.set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    if xticks is not None:
        ax.set_xticks(xticks)
    ax.set_xlabel(xlab)
    xa = 0.99 if adverse_right else 0.09   # clear of a panel label at the top left
    ha = "right" if adverse_right else "left"
    arrow = "adverse $\\rightarrow$" if adverse_right else "$\\leftarrow$ adverse"
    ax.text(xa, 1.0, arrow, transform=ax.transAxes, fontsize=7, ha=ha, va="bottom", color="#777")


def main():
    apply_theme("paper")
    tp_mmlu, tp_mmlu_pool = load("results/analysis/matched_boot_afrimmlu_lad10_tp.txt")
    tp_xnli, tp_xnli_pool = load("results/analysis/matched_boot_afrixnli_cap7_tp.txt")
    sc_mmlu, sc_mmlu_pool = load("results/analysis/matched_sc_afrimmlu.txt")
    vb_mmlu, vb_mmlu_pool = load("results/analysis/matched_boot_afrimmlu_cap7_verb.txt")
    groups = [("token probability, AfriMMLU", SIGNAL["tp"], tp_mmlu, tp_mmlu_pool),
              ("token probability, AfriXNLI", SIGNAL["tp"], tp_xnli, tp_xnli_pool),
              ("self-consistency, AfriMMLU", SIGNAL["sc"], sc_mmlu, sc_mmlu_pool),
              ("verbalised, AfriMMLU", SIGNAL["vb"], vb_mmlu, vb_mmlu_pool)]
    ece_lab = r"$\Delta$ECE, African $-$ selected English"

    # Two-panel version (calibration + discrimination) for the appendix, at \textwidth.
    fig, axes = plt.subplots(1, 2, figsize=(PRINT_WIDTH["full"], 5.6), sharey=True)
    draw(axes[0], groups, "ece", 0.05, ece_lab, adverse_right=True)
    draw(axes[1], groups, "auroc", 0.03, r"$\Delta$AUROC, African $-$ selected English",
         adverse_right=False)
    panel_label(axes[0], "a"); panel_label(axes[1], "b")
    save_figure(fig, "paper/figures/preview/forest")
    save_figure(fig, "paper/figures/forest", exts=("pdf",))
    plt.close(fig)
    print("wrote paper/figures/preview/forest.png and paper/figures/forest.pdf")

    # Calibration-only single-column version for the body, at \columnwidth.
    fig, ax = plt.subplots(figsize=(PRINT_WIDTH["column"], 5.0))
    draw(ax, groups, "ece", 0.05, ece_lab, adverse_right=True)
    save_figure(fig, "paper/figures/preview/forest_ece")
    save_figure(fig, "paper/figures/forest_ece", exts=("pdf",))
    plt.close(fig)
    print("wrote paper/figures/forest_ece.pdf (calibration panel only)")


if __name__ == "__main__":
    main()
