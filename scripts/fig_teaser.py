#!/usr/bin/env python3
"""Figure 1 (paper/figures/teaser.pdf), with a PNG preview in paper/figures/preview/, and the
same panels split into two one-column figures (teaser_curve.pdf, teaser_coverage.pdf).

(a) accuracy vs AUROC per (model, language) cell, with Belebele and mid-tier Global-MMLU
overlays and a zoomed inset; (b) per-language coverage at English-level risk;
(c) effect of Platt recalibration on ECE and coverage.
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from africal.languages import TIER
from africal.metrics import auroc, coverage_to_match_risk
from scripts.fig_style import (GROUP, HATCH, LADDER, LANG_NAME, NEUTRAL, PRINT_WIDTH,
                               apply_theme, family_of, fmt_num, panel_label, save_figure)

OUT = "paper/figures/preview"
# Mid-tier Global-MMLU languages, drawn as an overlay and not used in the fit.
MID_LANGS = {"fr", "hi", "vi", "tr", "id", "bn"}


def cells(path):
    agg = defaultdict(lambda: [[], []])
    with open(path) as f:
        for r in csv.DictReader(f):
            agg[(r["model"], r["lang"])][0].append(float(r["conf"]))
            agg[(r["model"], r["lang"])][1].append(int(r["correct"]))
    out = []
    for (m, lang), (c, y) in agg.items():
        if len(y) < 30:
            continue
        out.append({"model": m, "lang": lang, "family": family_of(m), "is_eng": lang == "eng",
                    "acc": float(np.mean(y)), "auroc": auroc(c, y), "conf": float(np.mean(c))})
    return out


def recal_numbers(path="results/analysis/recal_afrimmlu.txt"):
    """African (ECE before, ECE after, C2MR before, C2MR after) from recalibration_test.py."""
    with open(path) as f:
        text = f.read()
    ece = re.search(r"^African\s+([\d.]+)\s+([\d.]+)", text, re.M)
    c2mr = re.search(r"^African C2MR \(mean\):\s+pre ([\d.]+)\s+->\s+post ([\d.]+)", text, re.M)
    return tuple(float(v) for v in ece.groups() + c2mr.groups())


def panel_accuracy_auroc(ax, tp, be, gm, column=False, label="a"):
    """Colour carries the language group and marker shape the benchmark. column=True puts
    the legend below the axes, for the one-column figure."""
    eng, afr = GROUP["eng"], GROUP["afr"]
    # Line fitted on the AfriMMLU and Belebele cells; r is reported over African cells only.
    pts = tp + be
    x = np.array([c["acc"] for c in pts]); y = np.array([c["auroc"] for c in pts])
    b, a = np.polyfit(x, y, 1)
    afr_mask = np.array([not c["is_eng"] for c in pts])
    r_afr = float(np.corrcoef(x[afr_mask], y[afr_mask])[0, 1])
    xs = np.linspace(x.min(), x.max(), 60)
    # 95% band for the fitted line: bootstrap over model-language pairs (fixed seed).
    rng = np.random.default_rng(20261106)
    fits = []
    for _ in range(2000):
        i = rng.integers(0, len(x), len(x))
        bb, aa = np.polyfit(x[i], y[i], 1)
        fits.append(aa + bb * xs)
    lo, hi = np.percentile(np.array(fits), [2.5, 97.5], axis=0)
    ax.fill_between(xs, lo, hi, color=NEUTRAL["mid"], alpha=0.22, lw=0, zorder=1)
    ax.plot(xs, a + b * xs, color=NEUTRAL["mid"], lw=1.3, zorder=2)
    ax.axhline(0.5, ls=(0, (4, 3)), color="#B0B0B0", lw=0.8, zorder=0)
    for c in tp:
        if c["is_eng"]:
            ax.scatter(c["acc"], c["auroc"], marker=eng["marker"], s=16, facecolors="none",
                       edgecolors=eng["color"], linewidths=0.9, zorder=4)
        else:
            ax.scatter(c["acc"], c["auroc"], marker=afr["marker"], s=9, color=afr["color"],
                       alpha=0.75, edgecolors="white", linewidths=0.25, zorder=3)
    for c in be:
        if not c["is_eng"]:
            ax.scatter(c["acc"], c["auroc"], marker="^", s=10, color=afr["color"],
                       alpha=0.5, edgecolors="white", linewidths=0.25, zorder=3)
    for c in gm:
        ax.scatter(c["acc"], c["auroc"], marker="s", s=8, color=NEUTRAL["mid"],
                   alpha=0.6, edgecolors="white", linewidths=0.25, zorder=3)
    # Qwen2.5 size ladder: mean over African cells per model.
    ladder = {}
    for m in LADDER:
        af = [c for c in tp if c["model"] == m and not c["is_eng"]]
        if af:
            ladder[m] = (np.mean([c["acc"] for c in af]), np.mean([c["auroc"] for c in af]))
    rx, ry = zip(*[ladder[m] for m in LADDER if m in ladder])
    ax.plot(rx, ry, ls=(0, (3, 1.2)), color="#000000", lw=1.3, zorder=5)
    handles = [
        Line2D([], [], ls="none", marker=eng["marker"], ms=4, mfc="none", mec=eng["color"],
               mew=0.9, label="English, AfriMMLU"),
        Line2D([], [], ls="none", marker=afr["marker"], ms=3.6, color=afr["color"],
               label="African, AfriMMLU"),
        Line2D([], [], ls="none", marker="^", ms=3.8, color=afr["color"], alpha=0.6,
               label="African, Belebele"),
        Line2D([], [], ls="none", marker="s", ms=3.4, color=NEUTRAL["mid"], alpha=0.7,
               label="Global-MMLU, non-African"),
        Line2D([], [], ls=(0, (3, 1.2)), color="#000000", lw=1.3, label="Qwen2.5 ladder"),
        Line2D([], [], ls="-", color=NEUTRAL["mid"], lw=1.3,
               label=f"Joint fit, slope {fmt_num(b, 2, signed=True)}\n"
                     f"(within-African $r$ = {r_afr:.2f})"),
    ]
    if column:
        # At one column an in-axes legend would cover the English points.
        ax.figure.legend(handles=handles,
                         loc="outside lower center", ncol=2, handlelength=1.5,
                         handletextpad=0.4, labelspacing=0.25, columnspacing=0.8,
                         borderaxespad=0.1)
    else:
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.0),
                  handlelength=1.5, handletextpad=0.4, labelspacing=0.2, borderaxespad=0.1)
    ax.set_xlabel("Accuracy")
    ax.set_ylabel("AUROC")
    ax.set_ylim(0.45, 0.98)

    # Inset on the dense low-accuracy cluster, with the line refitted on the points in the box.
    bx0, bx1, by0, by1 = 0.25, 0.46, 0.50, 0.68
    axins = ax.inset_axes([0.60, 0.07, 0.38, 0.36])
    inb = (x >= bx0) & (x <= bx1) & (y >= by0) & (y <= by1)
    bi, ai = np.polyfit(x[inb], y[inb], 1)
    r_in = float(np.corrcoef(x[inb], y[inb])[0, 1])
    print(f"  inset (dense cluster, n={int(inb.sum())}): slope {bi:+.3f}, r={r_in:.3f}")
    xsi = np.linspace(bx0, bx1, 30)
    axins.plot(xsi, ai + bi * xsi, color=NEUTRAL["mid"], lw=1.1, zorder=2)
    for c in tp + be + gm:
        if not (bx0 <= c["acc"] <= bx1 and by0 <= c["auroc"] <= by1):
            continue
        mk = ("s" if c in gm else "^" if c in be else ("D" if c["is_eng"] else "o"))
        col = (NEUTRAL["mid"] if c in gm else eng["color"] if c["is_eng"] else afr["color"])
        axins.scatter(c["acc"], c["auroc"], marker=mk, s=6, color=col,
                      alpha=0.7, edgecolors="white", linewidths=0.2, zorder=3)
    axins.plot(rx, ry, ls=(0, (3, 1.2)), color="#000000", lw=1.1, zorder=5)
    axins.set_xlim(bx0, bx1); axins.set_ylim(by0, by1)
    axins.set_xticks([0.3, 0.4]); axins.set_yticks([0.55, 0.65])
    axins.tick_params(labelsize=7, length=2, pad=1)
    axins.set_title(f"in-cluster slope {fmt_num(bi, 2, signed=True)}", fontsize=7.5, pad=2)
    ax.indicate_inset_zoom(axins, edgecolor="#999", lw=0.7)
    if label:
        panel_label(ax, label)


def panel_c2mr_perlang(ax, label="b"):
    """Per-language C2MR, each model's English risk as its budget, averaged over models
    (same computation as the appendix C2MR figure)."""
    eng, afr = GROUP["eng"], GROUP["afr"]
    per_model = defaultdict(dict)   # model -> lang -> c2mr
    agg = defaultdict(lambda: defaultdict(lambda: [[], []]))
    with open("results/analysis/items_cap7_afrimmlu_tp.csv") as f:
        for r in csv.DictReader(f):
            agg[r["model"]][r["lang"]][0].append(float(r["conf"]))
            agg[r["model"]][r["lang"]][1].append(int(r["correct"]))
    for m, langs in agg.items():
        if "eng" not in langs:
            continue
        budget = 1.0 - float(np.mean(langs["eng"][1]))
        for lang, (c, y) in langs.items():
            if lang == "eng" or TIER.get(lang, -1) not in (0, 1, 2):
                continue
            per_model[m][lang] = coverage_to_match_risk(np.array(c), np.array(y), budget)
    lang_vals = {}
    for lang in {l for m in per_model.values() for l in m}:
        vals = [per_model[m][lang] for m in per_model if lang in per_model[m]]
        lang_vals[lang] = float(np.mean(vals))
    order = sorted(lang_vals, key=lang_vals.get, reverse=True)
    ys = np.arange(len(order))
    ax.barh(ys, [lang_vals[l] for l in order], color=afr["color"], alpha=0.9, height=0.72)
    ax.axvline(1.0, color=eng["color"], lw=1.4)
    ax.text(0.97, -0.6, "English = 1.0\n(by definition)", ha="right", va="top",
            fontsize=7.5, color=eng["color"])
    mean_v = float(np.mean(list(lang_vals.values())))
    ax.axvline(mean_v, color=NEUTRAL["mid"], lw=0.9, ls=(0, (4, 3)))
    ax.text(mean_v + 0.03, len(order) - 1, f"mean {fmt_num(mean_v, 2)}", fontsize=7.5,
            color=NEUTRAL["dark"], va="center")
    ax.set_yticks(ys); ax.set_yticklabels([LANG_NAME[l] for l in order])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.09)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xlabel("Coverage at English-level risk")
    if label:
        panel_label(ax, label)


def panel_recal(ax, column=False, label="c"):
    """African ECE and C2MR before and after Platt recalibration (mean over African cells).
    Raw is dark grey and hatched, Platt-scaled light grey and plain. column=True adds headroom
    so the rotated ECE label clears the legend."""
    ece_pre, ece_post, c2mr_pre, c2mr_post = recal_numbers()
    groups = [("ECE", ece_pre, ece_post, 2), ("C2MR", c2mr_pre, c2mr_post, 3)]
    xs = [0, 1]
    w = 0.36
    raw = dict(color="#4D4D4D", edgecolor="white", hatch=HATCH["before"], lw=0)
    platt = dict(color=NEUTRAL["light"], edgecolor=NEUTRAL["dark"], lw=0.6)
    for x, (lab, before, after, nd) in zip(xs, groups):
        ax.bar(x - w / 2, before, width=w, **raw)
        ax.bar(x + w / 2, after, width=w, **platt)
        for xx, v in ((x - w / 2, before), (x + w / 2, after)):
            ax.text(xx, v + 0.012, fmt_num(v, nd), ha="center", va="bottom", fontsize=7,
                    rotation=90)
    ax.bar(0, 0, label="raw", **raw)
    ax.bar(0, 0, label="Platt-scaled", **platt)
    ax.legend(loc="upper right", handlelength=1.3, handletextpad=0.4, borderaxespad=0.1)
    ax.set_xticks(xs)
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, 0.62 if column else 0.56)
    ax.grid(axis="x", visible=False)
    if label:
        panel_label(ax, label)


def main():
    tp = cells("results/analysis/items_lad10_afrimmlu_tp.csv")
    be = cells("results/analysis/items_belebele_tp.csv")
    gm = [c for c in cells("results/analysis/items_gmmid_tp.csv") if c["lang"] in MID_LANGS]
    apply_theme("paper")

    fig = plt.figure(figsize=(PRINT_WIDTH["full"], 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.35, 1.0, 0.72])
    panel_accuracy_auroc(fig.add_subplot(gs[0, 0]), tp, be, gm)
    panel_c2mr_perlang(fig.add_subplot(gs[0, 1]))
    panel_recal(fig.add_subplot(gs[0, 2]))
    save_figure(fig, f"{OUT}/teaser")
    save_figure(fig, "paper/figures/teaser")
    plt.close(fig)
    print(f"  wrote {OUT}/teaser.png and paper/figures/teaser.pdf")

    # The same panels as two one-column figures: (a) alone, then (b) and (c) side by side.
    fig = plt.figure(figsize=(PRINT_WIDTH["column"], 3.15))
    panel_accuracy_auroc(fig.add_subplot(111), tp, be, gm, column=True, label=None)
    save_figure(fig, "paper/figures/teaser_curve", exts=("pdf",))
    plt.close(fig)
    fig = plt.figure(figsize=(PRINT_WIDTH["column"], 2.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.72])
    panel_c2mr_perlang(fig.add_subplot(gs[0, 0]), label="a")
    panel_recal(fig.add_subplot(gs[0, 1]), column=True, label="b")
    save_figure(fig, "paper/figures/teaser_coverage", exts=("pdf",))
    plt.close(fig)
    print("  wrote paper/figures/teaser_curve.pdf and paper/figures/teaser_coverage.pdf")


if __name__ == "__main__":
    main()
