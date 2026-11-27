"""Section 5.1 figure: the African-English AUROC gap as a function of the English reference set.

Panel (a): the gap as English is restricted to items above difficulty quantile q, for all
African items and for the same items in both languages, then the hard-tail, difficulty-
reweighted and equal-difficulty estimates. Panel (b): English accuracy and AUROC per cut-off.
Input: estimates.csv in a task directory written by reference_set_sensitivity.py.

    python -m scripts.fig_reference_set --estimates <task directory> --out <path>
"""
from __future__ import annotations

import argparse

from scripts.fig_style import GROUP, NEUTRAL, PRINT_WIDTH, apply_theme, panel_label, save_figure
from scripts.reference_set_sensitivity import QS, read_estimates

SINGLE = [("ALL|hardtail|dAUROC", "Hard\ntail"),
          ("ALL|R2tilt|dAUROC", "Re-\nweight"),
          ("ALL|AROC|dAUROC_eqw", "Equal\ndiff.")]


def collect(est):
    """Pull the series the figure draws out of an estimates mapping."""
    def series(stat):
        return [est[f"ALL|R1|q={q:.1f}|{stat}"] for q in QS]
    return {
        "q": QS,
        "gap": series("dAUROC"),
        "gap_paired": series("dAUROC_paired"),
        "eng_acc": [e["point"] for e in series("eng_acc")],
        "eng_auroc": [e["point"] for e in series("eng_auroc")],
        "afr_acc": est["ALL|full|afr_acc"]["point"],
        "afr_auroc": est["ALL|full|afr_auroc"]["point"],
        "single": [(label, est[key]) for key, label in SINGLE],
    }


def draw(data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    apply_theme("paper")
    eng, afr = GROUP["eng"], GROUP["afr"]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(PRINT_WIDTH["column"], 3.55), sharex=True,
                                      gridspec_kw={"height_ratios": [1.25, 1]})
    q = data["q"]
    # (a) The two reference sets are not language groups, so they use neutral greys:
    # dark solid with filled circles against mid-grey dashed with hollow triangles.
    for key, colour, ls, marker, mfc, band, label in (
            ("gap", NEUTRAL["dark"], "-", "o", NEUTRAL["dark"], 0.18, "All African questions"),
            ("gap_paired", NEUTRAL["mid"], "--", "v", "white", 0.12, "Same questions, both languages")):
        pts = data[key]
        top.fill_between(q, [p["lo95"] for p in pts], [p["hi95"] for p in pts],
                         color=colour, alpha=band, lw=0)
        top.plot(q, [p["point"] for p in pts], color=colour, ls=ls, marker=marker, ms=3,
                 mfc=mfc, lw=1.2, label=label)
    xs = [1.15, 1.37, 1.59]
    for x, (label, e) in zip(xs, data["single"]):
        top.errorbar([x], [e["point"]], yerr=[[e["point"] - e["lo95"]], [e["hi95"] - e["point"]]],
                     fmt="s", color=NEUTRAL["dark"], ms=3.2, capsize=1.5, lw=1)
        # Name each summary point where it is drawn, so panel (a) reads without panel (b)'s axis.
        top.text(x, e["hi95"] + 0.035, label, ha="center", va="bottom", fontsize=6.5,
                 linespacing=0.9, color=NEUTRAL["dark"])
    top.axhline(0, color=NEUTRAL["mid"], lw=0.7)
    top.axvline(1.02, color="#999999", lw=0.6, ls=":")
    top.set_ylabel("AUROC, African − English")
    top.legend(loc="upper left", handlelength=2.2, labelspacing=0.3)
    panel_label(top, "a")

    # (b) English (blue diamonds) against African (vermillion circles); line style separates
    # accuracy from AUROC.
    bottom.plot(q, data["eng_acc"], color=eng["color"], marker=eng["marker"], ms=3, lw=1.2,
                ls="-", label="English accuracy")
    bottom.plot(q, data["eng_auroc"], color=eng["color"], marker=eng["marker"], ms=3, lw=1.2,
                ls="-.", mfc="white", label="English AUROC")
    bottom.hlines(data["afr_acc"], -0.04, 0.95, color=afr["color"], lw=1.0, ls=":")
    bottom.hlines(data["afr_auroc"], -0.04, 0.95, color=afr["color"], lw=1.0, ls="--")
    for val in (data["afr_acc"], data["afr_auroc"]):   # group marker only, no extra values
        bottom.plot([0.95], [val], ls="none", marker=afr["marker"], ms=3,
                    color=afr["color"], mfc="white" if val == data["afr_auroc"] else afr["color"])
    bottom.hlines(0.5, -0.04, 0.95, color="#999999", lw=0.5)
    bottom.set_ylabel("Accuracy and AUROC")
    bottom.set_xlabel("English difficulty cut-off $q$")
    handles, labels = bottom.get_legend_handles_labels()
    handles += [Line2D([], [], color=afr["color"], ls=":", lw=1.0, marker=afr["marker"], ms=3),
                Line2D([], [], color=afr["color"], ls="--", lw=1.0, marker=afr["marker"], ms=3,
                       mfc="white")]
    labels += ["African accuracy", "African AUROC"]
    bottom.legend(handles, labels, loc="center right", bbox_to_anchor=(1.03, 0.62),
                  handlelength=1.6, handletextpad=0.4, labelspacing=0.25, borderaxespad=0)
    panel_label(bottom, "b")
    bottom.set_xticks([0, 0.3, 0.6, 0.9])
    bottom.set_xticklabels(["0", "0.3", "0.6", "0.9"])
    for ax in (top, bottom):
        ax.set_xlim(-0.04, 1.7)
    path = save_figure(fig, out)
    plt.close(fig)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--estimates", required=True,
                    help="task directory holding estimates.csv, e.g. .../afrimmlu_tp")
    ap.add_argument("--out", required=True, help="output path without extension")
    args = ap.parse_args(argv)
    print(draw(collect(read_estimates(args.estimates)), args.out))


if __name__ == "__main__":
    main()
