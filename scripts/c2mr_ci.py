#!/usr/bin/env python3
"""C2MR point estimates with id-clustered bootstrap CIs.

Reports (a) the mean over models of each model's mean over African languages (the Table 1
reading) and (b) the mean over models with all African rows pooled per model (the
recalibration-table reading). Each replicate resamples question ids and recomputes the English
full-coverage risk budget, so the CI includes the budget's own sampling noise.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict

import numpy as np

from africal.languages import TIER
from africal.metrics import coverage_to_match_risk
from scripts.matched_accuracy_bootstrap import pool


def load(path):
    """rows[model]['eng'|lang][id] = list of (conf, correct); African langs kept separate."""
    rows = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with open(path) as f:
        for r in csv.DictReader(f):
            m, lang, i = r["model"], r["lang"], int(r["id"])
            if lang == "eng" or TIER.get(lang, -1) in (0, 1, 2):
                rows[m][lang][i].append((float(r["conf"]), int(r["correct"])))
    return rows


def c2mr_both(rows, model, sel_ids):
    """(mean-over-languages, languages-pooled) C2MR for one model on an id draw."""
    _, ey = pool(rows[model]["eng"], sel_ids)
    if ey.size == 0:
        return np.nan, np.nan
    budget = 1.0 - float(ey.mean())
    per_lang, all_c, all_y = [], [], []
    for lang in rows[model]:
        if lang == "eng":
            continue
        c, y = pool(rows[model][lang], sel_ids)
        if y.size == 0:
            continue
        per_lang.append(coverage_to_match_risk(c, y, budget))
        all_c.append(c)
        all_y.append(y)
    if not per_lang:
        return np.nan, np.nan
    pooled = coverage_to_match_risk(np.concatenate(all_c), np.concatenate(all_y), budget)
    return float(np.mean(per_lang)), float(pooled)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--task", default="")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = load(args.csv)
    models = sorted(rows)
    ids = None
    for m in models:
        s = set(rows[m]["eng"])
        ids = s if ids is None else ids & s
    ids = np.array(sorted(ids))
    print(f"# C2MR with id-clustered bootstrap  task={args.task or args.csv}")
    print(f"# models ({len(models)}): {models}; shared ids: {len(ids)}\n")

    print(f"  {'model':24} {'mean-over-langs':>15} {'langs-pooled':>13}")
    pts_ml, pts_lp = [], []
    for m in models:
        ml, lp = c2mr_both(rows, m, list(ids))
        pts_ml.append(ml)
        pts_lp.append(lp)
        print(f"  {m[:24]:24} {ml:15.3f} {lp:13.3f}")
    print(f"  {'grand mean':24} {np.mean(pts_ml):15.3f} {np.mean(pts_lp):13.3f}")

    rng = np.random.default_rng(args.seed)
    n = len(ids)
    bs_ml, bs_lp = [], []
    for _ in range(args.n_boot):
        draw = list(ids[rng.integers(0, n, n)])
        vs_ml, vs_lp = [], []
        for m in models:
            ml, lp = c2mr_both(rows, m, draw)
            if not np.isnan(ml):
                vs_ml.append(ml)
                vs_lp.append(lp)
        if vs_ml:
            bs_ml.append(np.mean(vs_ml))
            bs_lp.append(np.mean(vs_lp))
    lo_ml, hi_ml = np.quantile(bs_ml, [0.025, 0.975])
    lo_lp, hi_lp = np.quantile(bs_lp, [0.025, 0.975])
    print(f"\n  mean-over-langs grand mean: {np.mean(pts_ml):.3f}  95% CI [{lo_ml:.3f},{hi_ml:.3f}]")
    print(f"  langs-pooled  grand mean: {np.mean(pts_lp):.3f}  95% CI [{lo_lp:.3f},{hi_lp:.3f}]")


if __name__ == "__main__":
    main()
