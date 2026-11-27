#!/usr/bin/env python3
"""Compact single-column say-know figure (writes <out-dir>/p1_sayknow_compact.{png,pdf}).

(a) mean token-prob and verbalised confidence and accuracy, English vs African, with faint
per-model lines; (b) per-cell ECE penalty of verbalised over token-prob confidence.
Uses the seven-model token-prob and verbalised AfriMMLU item CSVs joined on the same items.

    python -m scripts.fig_sayknow_compact --out-dir DIR [--audit-dir DIR]
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict

import numpy as np

from africal.metrics import expected_calibration_error
from scripts.fig_style import (GROUP, NEUTRAL, PRINT_WIDTH, SIGNAL, apply_theme, fmt_num,
                               panel_label, save_figure)
from scripts.make_paper_figures import audit_interval


def load_joined(tp_path="results/analysis/items_cap7_afrimmlu_tp.csv",
                vb_path="results/analysis/items_cap7_afrimmlu_verb.csv"):
    def _load(path):
        d = {}
        for r in csv.DictReader(open(path)):
            d[(r["model"], r["lang"], r["id"], r["rotation"])] = (float(r["conf"]), int(r["correct"]))
        return d
    TP = _load(tp_path)
    VB = _load(vb_path)
    agg = defaultdict(lambda: {"y": [], "y_vb": [], "tp": [], "vb": []})
    for k in sorted(TP.keys() & VB.keys()):
        agg[(k[0], k[1])]["y"].append(TP[k][1])
        agg[(k[0], k[1])]["y_vb"].append(VB[k][1])
        agg[(k[0], k[1])]["tp"].append(TP[k][0])
        agg[(k[0], k[1])]["vb"].append(VB[k][0])
    cells = []
    for (m, l), d in agg.items():
        if len(d["y"]) < 30:
            continue
        cells.append({
            "model": m, "eng": l == "eng",
            "acc": float(np.mean(d["y"])),
            "acc_vb": float(np.mean(d["y_vb"])),
            "tp": float(np.mean(d["tp"])), "vb": float(np.mean(d["vb"])),
            "pen": expected_calibration_error(np.array(d["vb"]), np.array(d["y_vb"]), adaptive=True)
                   - expected_calibration_error(np.array(d["tp"]), np.array(d["y"]), adaptive=True)})
    return cells


def main():
    import matplotlib
    matplotlib.use("Agg")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--audit-dir", help="Use question-ID bootstrap intervals from response_prompt_audit.py")
    args = ap.parse_args()
    import matplotlib.pyplot as plt
    apply_theme("paper")
    cells = load_joined()
    eng = [c for c in cells if c["eng"]]
    afr = [c for c in cells if not c["eng"]]
    gm = lambda rows, k: float(np.mean([r[k] for r in rows]))
    tp, vb = SIGNAL["tp"], SIGNAL["vb"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(PRINT_WIDTH["column"], 2.69),
                                   gridspec_kw={"height_ratios": [1.3, 1.0]})

    # (a) group means, with faint per-model lines
    xs = [0, 1]
    for m in sorted({c["model"] for c in cells}):
        me = [c for c in eng if c["model"] == m]
        ma = [c for c in afr if c["model"] == m]
        if not me or not ma:
            continue
        ax1.plot(xs, [gm(me, "tp"), gm(ma, "tp")], color=tp["color"], ls=tp["ls"], lw=0.6,
                 alpha=0.25)
        ax1.plot(xs, [gm(me, "vb"), gm(ma, "vb")], color=vb["color"], ls=vb["ls"], lw=0.6,
                 alpha=0.35)
    # Accuracy of each prompt in grey with open markers; confidence in the signal colours.
    for key, col, ls, mk, mfc, lab in (
            ("acc", NEUTRAL["mid"], tp["ls"], tp["marker"], "white", "token-probability accuracy"),
            ("acc_vb", NEUTRAL["mid"], vb["ls"], vb["marker"], "white", "verbalised accuracy"),
            ("tp", tp["color"], tp["ls"], tp["marker"], tp["color"], "token probability"),
            ("vb", vb["color"], vb["ls"], vb["marker"], vb["color"], "verbalised")):
        ys = [gm(eng, key), gm(afr, key)]
        ax1.plot(xs, ys, color=col, ls=ls, lw=1.6, marker=mk, ms=4.5, mfc=mfc, mec=col,
                 mew=0.9, zorder=5)
        offset = -5 if key == "acc" else 5 if key == "acc_vb" else 0
        ax1.annotate(lab, (1, ys[1]), xytext=(6, offset), textcoords="offset points",
                     fontsize=7.5, color=col if key in ("tp", "vb") else NEUTRAL["dark"],
                     va="center")
    ax1.fill_between(xs, [gm(eng, "tp"), gm(afr, "tp")], [gm(eng, "vb"), gm(afr, "vb")],
                     color=vb["color"], alpha=0.15, zorder=0)
    ax1.set_xticks(xs); ax1.set_xticklabels(["English", "African"])
    ax1.set_xlim(-0.12, 2.05); ax1.set_ylim(0.25, 1.02)
    ax1.set_ylabel("Mean value")
    panel_label(ax1, "a")

    # (b) per-cell ECE penalty (verbalised - token probability)
    rng = np.random.default_rng(0)
    for group, x0, g in ((eng, 0, GROUP["eng"]), (afr, 1, GROUP["afr"])):
        vals = [c["pen"] for c in group]
        jitter = rng.uniform(-0.13, 0.13, len(vals))
        ax2.scatter(x0 + jitter, vals, s=7, color=g["color"], marker=g["marker"], alpha=0.55,
                    edgecolors="white", linewidths=0.3, zorder=3)
        m = float(np.mean(vals))
        if args.audit_dir:
            group_name = "English" if x0 == 0 else "African"
            mu, lo, hi = audit_interval(args.audit_dir, "vb_minus_tp_adaptive_ece", group_name,
                                       expected_mean=m, expected_models=len({c['model'] for c in group}))
            ax2.errorbar(x0, mu, yerr=[[max(0, mu - lo)], [max(0, hi - mu)]], fmt="none",
                         color="black", capsize=3, lw=0.9, zorder=5)
        ax2.plot([x0 - 0.22, x0 + 0.22], [m, m], color="black", lw=1.4, zorder=4)
        ax2.annotate(fmt_num(m, 3, signed=True), (x0 + 0.29, m), fontsize=7.5, va="center")
    ax2.axhline(0, color="#888", lw=0.7)
    ax2.set_xticks([0, 1]); ax2.set_xticklabels(["English cells", "African cells"])
    ax2.set_xlim(-0.5, 1.7)
    ax2.set_ylabel("ECE: verbalised\n− token probability")
    panel_label(ax2, "b")

    os.makedirs(args.out_dir, exist_ok=True)
    save_figure(fig, f"{args.out_dir}/p1_sayknow_compact")
    print(f"wrote {args.out_dir}/p1_sayknow_compact.png  "
          f"(means: Eng pen {gm(eng,'pen'):+.3f}, Afr pen {gm(afr,'pen'):+.3f})")


if __name__ == "__main__":
    main()
