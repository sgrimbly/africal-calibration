#!/usr/bin/env python3
"""Sources for several numbers quoted in the paper body.

  (1) Per-language translate-test deltas, averaged over models.
  (2) Worst-case selection correction of the pooled translate-test delta over slope span 1.4-2.5.
  (3) C2MR-on-accuracy R^2 per language and per cell (seven-model roster), and Spearman of
      the per-language residuals against Joshi tier.
  (4) Williams test comparing r(acc, wiki) with r(acc, cc100) on the shared languages.
Writes results/analysis/paper_numbers.txt.
"""
from __future__ import annotations

import csv
from collections import defaultdict

import numpy as np
from scipy import stats

from africal.languages import AFRICAN, TIER
from africal.metrics import coverage_to_match_risk
from scripts import translate_test
from scripts.matched_accuracy_bootstrap import degrade_english, pool
from scripts.matched_robustness import sep

SLOPE_SPAN = (1.4, 2.5)  # range of per-cell selection slopes reported in the appendix


def load_tt_by_lang(path):
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["lang"] == "eng":
                continue
            out[r["lang"]][r["model"]][int(r["id"])].append((float(r["conf"]), int(r["correct"])))
    return out


def main():
    L = ["# Translate-test and coverage supplement", ""]

    eng = translate_test.load_eng(["results/analysis/items_cap7_afrimmlu_tp.csv",
                                   "results/analysis/items_lad10_afrimmlu_tp.csv"])
    tt_all = translate_test.load_tt("results/analysis/items_tt_afrimmlu.csv")
    tt_lang = load_tt_by_lang("results/analysis/items_tt_afrimmlu.csv")
    models = sorted(set(tt_all) & set(eng))
    diffs = {m: translate_test.crossfit_difficulty(eng, m) for m in models}

    L.append("## (1) Translate-test delta per language (mean over models; point estimates)")
    n_pos_lang = 0
    for lang in sorted(tt_lang):
        ds = []
        for m in models:
            ids = sorted(set(eng[m]) & set(tt_lang[lang].get(m, {})))
            if not ids:
                continue
            r = translate_test.delta_cell(eng[m], tt_lang[lang][m], ids, diffs[m])
            if r is not None:
                ds.append(r["delta"])
        mean_d = float(np.mean(ds))
        n_pos_lang += mean_d > 0
        L.append(f"  {lang}  delta={mean_d:+.3f}  (models n={len(ds)}, "
                 f"positive in {sum(d > 0 for d in ds)}/{len(ds)})")
    L.append(f"  positive per-language mean delta in {n_pos_lang}/{len(tt_lang)} languages")
    L.append("")

    # x_m = sep(translated pool) - sep(degraded English).
    L.append("## (2) Worst-case selection correction (pooled tt delta - beta * xbar_tt)")
    xs, deltas = [], []
    for m in models:
        ids = sorted(set(eng[m]) & set(tt_all[m]))
        r = translate_test.delta_cell(eng[m], tt_all[m], ids, diffs[m])
        if r is None:
            continue
        tt_c, tt_y = pool(tt_all[m], ids)
        deg_c, deg_y = degrade_english(eng[m], ids, diffs[m], r["acc_tt"])
        x_m = sep(tt_c, tt_y) - sep(deg_c, deg_y)
        xs.append(x_m)
        deltas.append(r["delta"])
        L.append(f"  {m[:24]:24}  delta={r['delta']:+.3f}  compression x={x_m:+.4f}")
    xbar, dbar = float(np.mean(xs)), float(np.mean(deltas))
    lo = dbar - SLOPE_SPAN[1] * xbar
    hi = dbar - SLOPE_SPAN[0] * xbar
    L.append(f"  pooled delta={dbar:+.3f}  xbar_tt={xbar:+.4f}")
    L.append(f"  corrected residual over slope span {SLOPE_SPAN}: "
             f"[{min(lo, hi):+.3f}, {max(lo, hi):+.3f}]  (uncorrected {dbar:+.3f})")
    L.append("")

    L.append("## (3) C2MR-on-accuracy regressions (each model's own English budget)")
    rows = defaultdict(lambda: defaultdict(lambda: [[], []]))  # model -> lang -> [conf, correct]
    engrisk = {}
    with open("results/analysis/items_cap7_afrimmlu_tp.csv") as f:
        for r in csv.DictReader(f):
            m, lang = r["model"], r["lang"]
            rows[m][lang][0].append(float(r["conf"]))
            rows[m][lang][1].append(int(r["correct"]))
    for m in rows:
        if "eng" in rows[m]:
            engrisk[m] = 1.0 - float(np.mean(rows[m]["eng"][1]))
    cell_c2mr, cell_acc = [], []
    lang_c2mr, lang_acc = {}, {}
    for lang in sorted(AFRICAN):
        vals, accs = [], []
        for m in rows:
            if lang not in rows[m] or m not in engrisk:
                continue
            conf = np.asarray(rows[m][lang][0])
            corr = np.asarray(rows[m][lang][1])
            v = coverage_to_match_risk(conf, corr, engrisk[m])
            a = float(corr.mean())
            vals.append(v)
            accs.append(a)
            cell_c2mr.append(v)
            cell_acc.append(a)
        lang_c2mr[lang] = float(np.mean(vals))
        lang_acc[lang] = float(np.mean(accs))
    xs16 = np.array([lang_acc[lang] for lang in sorted(AFRICAN)])
    ys16 = np.array([lang_c2mr[lang] for lang in sorted(AFRICAN)])
    b, a0 = np.polyfit(xs16, ys16, 1)
    r2_lang = float(np.corrcoef(xs16, ys16)[0, 1] ** 2)
    resid = ys16 - (a0 + b * xs16)
    tiers = np.array([TIER[lang] for lang in sorted(AFRICAN)])
    rho, p = stats.spearmanr(resid, tiers)
    r2_cell = float(np.corrcoef(cell_acc, cell_c2mr)[0, 1] ** 2)
    L.append(f"  per-language (n={len(xs16)}): R^2 = {r2_lang:.3f}  (slope {b:+.3f})")
    L.append(f"  per-cell (n={len(cell_c2mr)}): R^2 = {r2_cell:.3f}")
    L.append(f"  per-language residual vs Joshi tier: Spearman rho={rho:+.3f}, p={p:.3f}")
    L.append("")

    L.append("## (4) Williams test: r(acc,wiki) vs r(acc,cc100), shared languages")
    with open("results/analysis/wiki_articles.csv") as f:
        wiki = {r["lang"]: float(r["wiki_articles"]) for r in csv.DictReader(f)}
    acc_l, cc_l = {}, {}
    with open("results/analysis/fertility_qwen25.csv") as f:
        for r in csv.DictReader(f):
            if r["lang"] == "eng":
                continue
            acc_l[r["lang"]] = float(r["acc"])
            if r["cc100_mb"] not in ("", "nan"):
                cc_l[r["lang"]] = float(r["cc100_mb"])
    shared = sorted(set(acc_l) & set(cc_l) & set(wiki))
    a = np.array([acc_l[lang] for lang in shared])
    w = np.log10([wiki[lang] for lang in shared])
    c = np.log10([cc_l[lang] for lang in shared])
    r12 = float(np.corrcoef(a, w)[0, 1])   # acc-wiki
    r13 = float(np.corrcoef(a, c)[0, 1])   # acc-cc100
    r23 = float(np.corrcoef(w, c)[0, 1])   # wiki-cc100
    n = len(shared)
    detR = 1 - r12**2 - r13**2 - r23**2 + 2 * r12 * r13 * r23
    rbar = 0.5 * (r12 + r13)
    t = (r12 - r13) * np.sqrt((n - 1) * (1 + r23) /
                              (2 * detR * (n - 1) / (n - 3) + rbar**2 * (1 - r23)**3))
    p_w = 2 * (1 - stats.t.cdf(abs(t), n - 3))
    L.append(f"  shared languages n={n}: r(acc,wiki)={r12:+.3f}  r(acc,cc100)={r13:+.3f}  "
             f"r(wiki,cc100)={r23:+.3f}")
    L.append(f"  Williams t({n-3}) = {t:+.3f},  two-sided p = {p_w:.3f}")

    out = "\n".join(L) + "\n"
    with open("results/analysis/paper_numbers.txt", "w") as f:
        f.write(out)
    print(out)


if __name__ == "__main__":
    main()
