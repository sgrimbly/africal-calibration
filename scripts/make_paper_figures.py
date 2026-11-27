#!/usr/bin/env python3
"""Paper figures in the shared Okabe-Ito style, written to paper/figures/ (PDF + PNG).

  resource.pdf     Wikipedia and CC-100 resource proxies vs AfriMMLU accuracy.
  saysknow.pdf     token-prob vs verbalised confidence, English vs African cells.
  c2mr.pdf         coverage-to-match-risk per language, ordered by resource tier.
saysknow and c2mr use the "paper" theme; the others use "minimal".
  reliability.pdf  reliability diagram, English vs African, one model.
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from africal.languages import TIER
from africal.metrics import coverage_to_match_risk, expected_calibration_error, reliability_curve
from scripts.fig_style import (GROUP, HATCH, LANG_NAME, PRINT_WIDTH, SIGNAL, apply_theme,
                               fmt_num, panel_label, save_figure)


def save(fig, out, name):
    fig.savefig(os.path.join(out, f"{name}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out, f"{name}.png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"  wrote {out}/{name}.pdf")


def fig_resource(out):
    with open("results/analysis/fertility_qwen25.csv") as f:
        fert = {r["lang"]: r for r in csv.DictReader(f)}
    with open("results/analysis/wiki_articles.csv") as f:
        wiki = {r["lang"]: float(r["wiki_articles"]) for r in csv.DictReader(f)}
    acc = {l: float(fert[l]["acc"]) for l in fert}
    cc = {l: (None if fert[l]["cc100_mb"] in ("", "None") else float(fert[l]["cc100_mb"])) for l in fert}

    def panel(ax, xs, ys, langs, xlabel):
        lx = np.log10(np.array(xs)); ay = np.array(ys)
        afr = np.array([l != "eng" for l in langs])
        r, p = stats.pearsonr(lx[afr], ay[afr]); rho, _ = stats.spearmanr(lx[afr], ay[afr])
        xa, ya = lx[afr], ay[afr]; gx = np.linspace(xa.min(), lx.max(), 50)
        rng = np.random.default_rng(0); preds = np.empty((2000, len(gx)))
        for i in range(2000):
            idx = rng.integers(0, len(xa), len(xa)); b, a = np.polyfit(xa[idx], ya[idx], 1); preds[i] = a + b * gx
        plo, phi = np.percentile(preds, [2.5, 97.5], axis=0)
        b, a = np.polyfit(xa, ya, 1)
        ax.fill_between(gx, plo, phi, color="#888888", alpha=0.15, lw=0, zorder=1)
        ax.plot(gx, a + b * gx, color="#444444", lw=1.6, zorder=2)
        for x, yy, l in zip(lx, ay, langs):
            eng = l == "eng"
            ax.scatter(x, yy, s=66 if eng else 40, marker="D" if eng else "o",
                       color="#0072B2" if eng else "#D55E00", edgecolors="white", linewidths=0.6, zorder=3)
            ax.annotate(l, (x, yy), textcoords="offset points", xytext=(4, 3), fontsize=6.5, color="#333")
        sig = "n.s." if p >= 0.05 else ("p<0.001" if p < 0.001 else f"p={p:.3f}")
        ax.text(0.04, 0.96, f"African fit: $r$={r:.2f}, $\\rho$={rho:.2f} ({sig})", transform=ax.transAxes,
                va="top", fontsize=8)
        ax.text(0.04, 0.88, "English shown, not in fit", transform=ax.transAxes,
                va="top", fontsize=6.5, color="#777", style="italic")
        ax.set_xlabel(xlabel)

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(8.2, 3.6), sharey=True)
    langs = list(acc)
    panel(axL, [wiki[l] for l in langs], [acc[l] for l in langs], langs, "Wikipedia articles (log$_{10}$)")
    axL.set_title("clean coverage (Wikipedia)"); axL.set_ylabel("mean AfriMMLU accuracy")
    lc = [l for l in acc if cc[l]]
    panel(axR, [cc[l] for l in lc], [acc[l] for l in lc], lc, "CC-100 size, MB (log$_{10}$)")
    axR.set_title("raw web-crawl (CC-100)")
    fig.tight_layout(); save(fig, out, "resource")


def audit_interval(audit_dir, metric, group, expected_mean, expected_models):
    """(estimate, lo, hi) for one group from the audit's group_metrics.csv. Raises if the
    audit's estimate or model count differs from the figure's."""
    path = os.path.join(audit_dir, "group_metrics.csv")
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r["task"] == "afrimmlu"
                and r["model"] == "ALL_AVAILABLE" and r["population"] == "paired_parseable"
                and r["group"] == group and r["metric"] == metric]
    if len(rows) != 1:
        raise ValueError(f"Missing or ambiguous audited figure estimate: {metric}/{group}")
    r = rows[0]
    if int(r["n_models"]) != expected_models or not np.isclose(float(r["estimate"]), expected_mean, atol=1e-10):
        raise ValueError("Audit and figure input populations disagree; regenerate the audit")
    return tuple(float(r[x]) for x in ("estimate", "lo", "hi"))


def fig_saysknow(out, audit_dir=None):
    # Join token-prob and verbalised on (model, lang, id, rotation) so both channels are measured
    # on the same items; each arm drops different unparsed rows.
    def load(path):
        with open(path) as f:
            return {(r["model"], r["lang"], r["id"], r["rotation"]): (float(r["conf"]), int(r["correct"]))
                    for r in csv.DictReader(f)}
    TP = load("results/analysis/items_cap7_afrimmlu_tp.csv")
    VB = load("results/analysis/items_cap7_afrimmlu_verb.csv")
    agg = defaultdict(lambda: {"y": [], "y_vb": [], "tp": [], "vb": []})
    for k in sorted(TP.keys() & VB.keys()):
        agg[(k[0], k[1])]["y"].append(TP[k][1])
        agg[(k[0], k[1])]["y_vb"].append(VB[k][1])
        agg[(k[0], k[1])]["tp"].append(TP[k][0])
        agg[(k[0], k[1])]["vb"].append(VB[k][0])
    cells = []
    for (m, lang), d in agg.items():
        if len(d["y"]) < 30:
            continue
        y, tp_c, vb_c = np.array(d["y"]), np.array(d["tp"]), np.array(d["vb"])
        cells.append({"model": m, "is_eng": lang == "eng", "acc": float(y.mean()),
                      "acc_vb": float(np.mean(d["y_vb"])),
                      "cf_tp": float(tp_c.mean()), "cf_vb": float(vb_c.mean()),
                      "ece_tp": expected_calibration_error(tp_c, y, adaptive=True),
                      "ece_vb": expected_calibration_error(vb_c, np.array(d["y_vb"]), adaptive=True)})
    # Within the African cells the confidence-vs-accuracy slope is about zero for both channels,
    # so the figure shows English-vs-African group means with CIs rather than a fitted trend.
    mdl = np.array([c["model"] for c in cells])
    eng = np.array([c["is_eng"] for c in cells])
    acc = np.array([c["acc"] for c in cells])

    def grp_ci(vals, mask, metric, nb=2000, seed=0):
        """Question-id interval from the audit if given, otherwise a model-clustered bootstrap."""
        if audit_dir:
            return audit_interval(audit_dir, metric, "English" if np.all(eng[mask]) else "African",
                                  float(vals[mask].mean()), len(np.unique(mdl[mask])))
        rng = np.random.default_rng(seed)
        v, m = vals[mask], mdl[mask]
        uc = np.unique(m); idx = {c: np.where(m == c)[0] for c in uc}
        bs = [v[np.concatenate([idx[c] for c in rng.choice(uc, len(uc), replace=True)])].mean()
              for _ in range(nb)]
        return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

    # Signals by SIGNAL on the left, language groups by GROUP on the right; drawn at \textwidth.
    apply_theme("paper")
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(PRINT_WIDTH["full"], 2.7))
    lims = [0.2, 1.0]
    axL.plot(lims, lims, ls=(0, (4, 3)), color="#B0B0B0", lw=0.8, zorder=1)
    # Rotate in data coordinates so the label follows the 45-degree line at any aspect ratio.
    axL.text(0.86, 0.88, "calibrated", rotation=45, rotation_mode="anchor",
             transform_rotates_text=True, color="#8A8A8A", fontsize=7, ha="center", va="bottom")
    for key, sig in (("cf_tp", SIGNAL["tp"]), ("cf_vb", SIGNAL["vb"])):
        col, mk, lab = sig["color"], sig["marker"], sig["label"]
        yv = np.array([c[key] for c in cells])
        own_acc = np.array([c["acc_vb" if key == "cf_vb" else "acc"] for c in cells])
        axL.scatter(own_acc, yv, s=10, color=col, alpha=0.25, marker=mk, edgecolors="none", zorder=2)
        ends = []
        for mask in (eng, ~eng):
            mu, lo, hi = grp_ci(yv, mask, "vb_mean_confidence" if key == "cf_vb" else "tp_mean_confidence")
            ax_ = float(own_acc[mask].mean())
            axL.errorbar(ax_, mu, yerr=[[mu - lo], [hi - mu]], fmt=mk, color=col, ms=5.5,
                         capsize=2.5, lw=1.2, mec="white", mew=0.5, zorder=5)
            ends.append((ax_, mu))
        (xe, ye), (xa, ya) = ends  # English, African group means
        axL.plot([xe, xa], [ye, ya], color=col, ls=sig["ls"], lw=1.6, zorder=4,
                 label=f"{lab}: {fmt_num(ya - ye, 2, signed=True)} English$\\to$African")
    axL.set_xlabel("Accuracy under each prompt"); axL.set_ylabel("Mean confidence")
    axL.set_xlim(0.2, 1.0); axL.set_ylim(0.2, 1.0)
    axL.legend(loc="lower right", handlelength=2.4)
    panel_label(axL, "a")

    # right: paired ECE penalty (verbalised - token-prob), group means with clustered CIs.
    axR.axhline(0, color="#B0B0B0", lw=0.8, zorder=1)
    pen = np.array([c["ece_vb"] - c["ece_tp"] for c in cells])
    for mask, g in [(eng, GROUP["eng"]), (~eng, GROUP["afr"])]:
        col, lab, mk = g["color"], g["label"], g["marker"]
        axR.scatter(acc[mask], pen[mask], s=12, color=col, alpha=0.35, edgecolors="none",
                    marker=mk, zorder=2, label=lab)
        mu, lo, hi = grp_ci(pen, mask, "vb_minus_tp_adaptive_ece")
        ax_ = float(acc[mask].mean())
        axR.errorbar(ax_, mu, yerr=[[mu - lo], [hi - mu]], fmt=mk, color=col, ms=6,
                     capsize=2.5, lw=1.2, mec="white", mew=0.5, zorder=5)
        axR.text(ax_, hi + 0.014, f"mean {fmt_num(mu, 3, signed=True)}", ha="center",
                 fontsize=7.5, color=col, zorder=6,
                 bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    axR.set_xlabel("Accuracy under the token-probability prompt")
    axR.set_ylabel("ECE: verbalised − token probability")
    axR.set_xlim(0.2, 1.0)
    axR.legend(loc="upper right")
    panel_label(axR, "b")
    save_figure(fig, os.path.join(out, "saysknow"))
    plt.close(fig)
    print(f"  wrote {out}/saysknow.pdf")
    apply_theme("minimal")


def fig_c2mr(out):
    # Each model's English full-coverage risk is its budget; per-language C2MR is averaged
    # across models (same computation as scripts/c2mr_ci.py).
    agg = defaultdict(lambda: {"eng": [[], []], "afr": defaultdict(lambda: [[], []])})
    with open("results/analysis/items_cap7_afrimmlu_tp.csv") as f:
        for r in csv.DictReader(f):
            m, lang = r["model"], r["lang"]; c, y = float(r["conf"]), int(r["correct"])
            if lang == "eng":
                agg[m]["eng"][0].append(c); agg[m]["eng"][1].append(y)
            elif TIER.get(lang, -1) in (0, 1, 2):
                agg[m]["afr"][lang][0].append(c); agg[m]["afr"][lang][1].append(y)
    by_lang = defaultdict(list)
    for m, d in agg.items():
        if not d["eng"][1]:
            continue
        er = 1.0 - float(np.mean(d["eng"][1]))
        for lang, (cc, yy) in d["afr"].items():
            by_lang[lang].append(coverage_to_match_risk(np.array(cc), np.array(yy), er))
    langs = sorted(by_lang, key=lambda l: (-TIER.get(l, -1), -np.mean(by_lang[l])))
    vals = [np.mean(by_lang[l]) for l in langs]
    # Horizontal bars at \columnwidth with full language names. Every bar is an African
    # language (vermillion); the resource tier is carried by shade and hatch (tier 2 solid,
    # tier 1 light and hatched), so it survives greyscale.
    apply_theme("paper")
    afr = GROUP["afr"]["color"]
    tier_style = {2: dict(facecolor=afr, edgecolor=afr, hatch=HATCH[2], lw=0.6),
                  1: dict(facecolor="#F6D5C2", edgecolor=afr, hatch=HATCH[1], lw=0.6),
                  0: dict(facecolor="#FFFFFF", edgecolor=afr, hatch=HATCH[0], lw=0.6)}
    fig, ax = plt.subplots(figsize=(PRINT_WIDTH["column"], 2.45))
    ys = np.arange(len(langs))
    for yy, l, v in zip(ys, langs, vals):
        ax.barh(yy, v, height=0.72, **tier_style[TIER.get(l)])
    ax.set_yticks(ys); ax.set_yticklabels([LANG_NAME[l] for l in langs])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()
    ax.set_ylim(len(langs) - 0.5, -0.5)
    ax.set_xlabel("Coverage-to-match-risk"); ax.set_xlim(0, max(0.3, max(vals) * 1.15))
    present = sorted({TIER.get(l) for l in langs}, reverse=True)
    handles = [mpatches.Patch(label=f"Tier {t}", **tier_style[t]) for t in present]
    ax.legend(handles=handles, loc="lower right", handlelength=1.6)
    save_figure(fig, os.path.join(out, "c2mr"))
    plt.close(fig)
    print(f"  wrote {out}/c2mr.pdf")
    apply_theme("minimal")


def fig_reliability(out, model="Qwen2.5-7B-Instruct"):
    agg = {"eng": [[], []], "afr": [[], []]}
    with open("results/analysis/items_lad10_afrimmlu_tp.csv") as f:
        for r in csv.DictReader(f):
            if r["model"] != model:
                continue
            grp = "eng" if r["lang"] == "eng" else ("afr" if TIER.get(r["lang"], -1) in (0, 1, 2) else None)
            if grp:
                agg[grp][0].append(float(r["conf"])); agg[grp][1].append(int(r["correct"]))
    fig, ax = plt.subplots(figsize=(4.3, 4.0))
    ax.plot([0, 1], [0, 1], ls=(0, (4, 3)), color="#B0B0B0", lw=1.0, label="perfect calibration")
    for grp, col, lab, mk, ls in [("eng", "#0072B2", "English", "D", "-"),
                                   ("afr", "#D55E00", "African", "o", (0, (5, 2)))]:
        confs, accs, counts = reliability_curve(agg[grp][0], agg[grp][1], n_bins=10, adaptive=True)
        m = counts > 0
        ax.plot(confs[m], accs[m], marker=mk, color=col, lw=1.6, linestyle=ls, label=lab, markersize=5)
    ax.set_xlabel("confidence"); ax.set_ylabel("empirical accuracy")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title(f"reliability ({model.split('-')[0]} {model.split('-')[1]})", fontsize=9)
    ax.legend(loc="upper left", fontsize=7.5)
    fig.tight_layout(); save(fig, out, "reliability")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="paper/figures")
    ap.add_argument("--sayknow-only", action="store_true")
    ap.add_argument("--c2mr-only", action="store_true", help="write only c2mr.{pdf,png}")
    ap.add_argument("--audit-dir", help="question-id intervals from response_prompt_audit.py")
    args = ap.parse_args()
    out = args.out_dir
    os.makedirs(out, exist_ok=True)
    apply_theme("minimal")
    print("# building paper figures ->", out)
    if args.sayknow_only:
        fig_saysknow(out, args.audit_dir)
    elif args.c2mr_only:
        fig_c2mr(out)
    else:
        fig_resource(out)
        fig_saysknow(out, args.audit_dir)
        fig_c2mr(out)
        fig_reliability(out)


if __name__ == "__main__":
    main()
