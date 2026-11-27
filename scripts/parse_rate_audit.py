#!/usr/bin/env python3
"""Parse-rate audit for the verbalised AfriMMLU arm.

Unparsed verbalised replies never reach the analysis CSVs, so the parse rate per cell is the
row count of items_cap7_afrimmlu_verb.csv over the 2000 prompted rows (500 items x 4
rotations). Reports parse rates by language and tier, token-prob accuracy of parsed vs
unparsed items, and verbalised accuracy, ECE and within-African slopes when unparsed rows
are dropped or counted wrong.
"""
from __future__ import annotations

import csv
from collections import defaultdict

import numpy as np
from scipy import stats

from africal.languages import TIER
from africal.metrics import expected_calibration_error

VERB_CSV = "results/analysis/items_cap7_afrimmlu_verb.csv"
TP_CSV = "results/analysis/items_cap7_afrimmlu_tp.csv"
N_EXPECTED = 2000  # 500 AfriMMLU items x 4 option rotations per (model, lang)


def slope_ci(xs, ys, models, n_boot=5000, seed=0):
    """(slope, lo, hi, r) for OLS ys ~ xs, with a 95% bootstrap CI resampling models."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    b1 = np.polyfit(xs, ys, 1)[0]
    r = float(np.corrcoef(xs, ys)[0, 1])
    rng = np.random.default_rng(seed)
    uniq = sorted(set(models))
    idx_by_m = {m: [i for i, mm in enumerate(models) if mm == m] for m in uniq}
    bs = []
    for _ in range(n_boot):
        draw = rng.choice(uniq, len(uniq), replace=True)
        ii = [i for m in draw for i in idx_by_m[m]]
        if len(set(xs[ii])) < 2:
            continue
        bs.append(np.polyfit(xs[ii], ys[ii], 1)[0])
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return b1, lo, hi, r


def load(path):
    """(model, lang) -> {(id, rotation): (conf, correct)}."""
    out = defaultdict(dict)
    with open(path) as f:
        for r in csv.DictReader(f):
            out[(r["model"], r["lang"])][(int(r["id"]), int(r["rotation"]))] = (
                float(r["conf"]), int(r["correct"]))
    return out


def aece(c, y):
    return expected_calibration_error(np.asarray(c, float), np.asarray(y, float),
                                      adaptive=True)


def policy_arrays(cell, policy):
    """(conf, correct) arrays for one verbalised cell under an unparsed-row policy."""
    c = np.array([v[0] for v in cell.values()], float)
    y = np.array([v[1] for v in cell.values()], float)
    n_miss = N_EXPECTED - len(cell)
    if policy == "drop" or n_miss <= 0:
        return c, y
    fill = float(c.mean()) if policy == "wrong_meanconf" else 1.0
    return (np.concatenate([c, np.full(n_miss, fill)]),
            np.concatenate([y, np.zeros(n_miss)]))


def main():
    verb, tp = load(VERB_CSV), load(TP_CSV)
    models = sorted({m for (m, _) in verb})
    langs = sorted({lang for (_, lang) in verb}, key=lambda lang: (-TIER[lang], lang))
    print("# Parse-rate audit, verbalised arm, AfriMMLU")
    print(f"# models ({len(models)}): {models}")
    print(f"# denominator: {N_EXPECTED} prompted rows per (model, lang); unparsed = shortfall")
    print(f"# parse rates from row counts in {VERB_CSV}")

    rate = {k: len(v) / N_EXPECTED for k, v in verb.items()}
    print(f"\n## 1. Verbalised parse rate per language (pooled over models; per-model min..max)")
    print(f"  {'lang':5} {'tier':>4} {'pooled':>7} {'min':>6} {'max':>6}")
    pooled_by_lang = {}
    for lang in langs:
        rs = [rate[(m, lang)] for m in models]
        pooled = sum(len(verb[(m, lang)]) for m in models) / (N_EXPECTED * len(models))
        pooled_by_lang[lang] = pooled
        print(f"  {lang:5} {TIER[lang]:4d} {pooled:7.3f} {min(rs):6.3f} {max(rs):6.3f}")
    ranked = sorted(pooled_by_lang, key=pooled_by_lang.get)
    print("  ranked (worst first): " + ", ".join(
        f"{lang}={pooled_by_lang[lang]:.3f}" for lang in ranked))

    cells = sorted(rate)
    tiers = [TIER[lang] for (_, lang) in cells]
    rates = [rate[k] for k in cells]
    rho, p = stats.spearmanr(tiers, rates)
    print(f"\n## 2. Tier association")
    print(f"  Spearman(parse rate, tier) over {len(cells)} cells: rho={rho:+.3f}  p={p:.2g}")
    for m in models:
        ks = [(m, lang) for lang in pooled_by_lang]
        r_m, _ = stats.spearmanr([TIER[lang] for (_, lang) in ks], [rate[k] for k in ks])
        print(f"    {m:24} rho={r_m:+.3f}")
    grp = {"tier 0-1": [lang for lang in pooled_by_lang if TIER[lang] <= 1],
           "tier 2": [lang for lang in pooled_by_lang if TIER[lang] == 2],
           "eng (5)": ["eng"]}
    for g, ls in grp.items():
        print(f"  mean pooled rate, {g:8}: "
              f"{np.mean([pooled_by_lang[lang] for lang in ls]):.3f}")

    print(f"\n## 3. Token-prob accuracy of verbalised-parsed vs unparsed items "
          f"(same model/lang/id/rotation)")
    acc_p_all, acc_u_all, n_u_all = [], [], 0
    per_lang = defaultdict(lambda: [[], []])
    for (m, lang), tcell in tp.items():
        vkeys = set(verb.get((m, lang), {}))
        for k, (_, corr) in tcell.items():
            (per_lang[lang][0] if k in vkeys else per_lang[lang][1]).append(corr)
    print(f"  {'lang':5} {'acc_parsed':>10} {'acc_unparsed':>12} {'n_unparsed':>10}")
    for lang in langs:
        ap, au = per_lang[lang]
        acc_p_all += ap
        acc_u_all += au
        n_u_all += len(au)
        if au:
            print(f"  {lang:5} {np.mean(ap):10.3f} {np.mean(au):12.3f} {len(au):10d}")
    print(f"  ALL   {np.mean(acc_p_all):10.3f} {np.mean(acc_u_all):12.3f} {n_u_all:10d}")

    policies = ["drop", "wrong_meanconf", "wrong_conf1"]
    print(f"\n## 4. Per-language verbalised accuracy / adaptive ECE under unparsed policies")
    print(f"  (pooled rows over models; a=drop  b=wrong@mean-conf  b'=wrong@conf1.0)")
    print(f"  {'lang':5} {'acc_a':>6} {'acc_b':>6} {'ece_a':>6} {'ece_b':>6} {'ece_b1':>7}")
    for lang in langs:
        out = {}
        for pol in policies:
            cs, ys = [], []
            for m in models:
                c, y = policy_arrays(verb[(m, lang)], pol)
                cs.append(c)
                ys.append(y)
            c, y = np.concatenate(cs), np.concatenate(ys)
            out[pol] = (float(y.mean()), aece(c, y))
        print(f"  {lang:5} {out['drop'][0]:6.3f} {out['wrong_meanconf'][0]:6.3f} "
              f"{out['drop'][1]:6.3f} {out['wrong_meanconf'][1]:6.3f} "
              f"{out['wrong_conf1'][1]:7.3f}")

    print(f"\n## 4b. Within-African slopes under each policy")
    print(f"  African cells only; cluster bootstrap over models; verbalised channel")
    tp_cells = {}
    for (m, lang), tcell in tp.items():
        if TIER[lang] <= 2:
            ys = [v[1] for v in tcell.values()]
            cs = [v[0] for v in tcell.values()]
            tp_cells[(m, lang)] = (float(np.mean(ys)), float(np.mean(cs)))
    for pol in policies:
        ks, acc, vconf, gap = [], [], [], []
        for (m, lang), cell in verb.items():
            if TIER[lang] > 2:
                continue
            c, y = policy_arrays(cell, pol)
            ks.append((m, lang))
            acc.append(float(y.mean()))
            vconf.append(float(c.mean()))
            gap.append(float(c.mean()) - tp_cells[(m, lang)][1])
        mods = [m for (m, _) in ks]
        s_v = slope_ci(acc, vconf, mods)
        s_g = slope_ci(acc, gap, mods)
        print(f"  policy {pol:14}: verb mean-conf~acc slope {s_v[0]:+.2f} "
              f"[{s_v[1]:+.2f},{s_v[2]:+.2f}]  channel-gap~acc slope {s_g[0]:+.2f} "
              f"[{s_g[1]:+.2f},{s_g[2]:+.2f}]  ({len(ks)} cells)")


if __name__ == "__main__":
    main()
