#!/usr/bin/env python3
"""Robustness of the matched-accuracy comparison to the cross-fit selection rule.

(A) Regress per-model dAUROC on the separation gap dsep; the intercept is dAUROC with the
    hard-item compression removed. (B) Leave one donor model out of the cross-fit difficulty.
(C) Random accuracy match: drop a random subset of correct English records. This leaves English
    separation intact, so it is a control, not a difficulty match.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict

import numpy as np

from africal.languages import TIER
from africal.metrics import auroc, expected_calibration_error
from scripts.matched_accuracy_bootstrap import pool


def ece(c, y):
    return expected_calibration_error(np.asarray(c, float), np.asarray(y, float), adaptive=True)


def load(path):
    rows = defaultdict(lambda: {"eng": defaultdict(list), "afr": defaultdict(list)})
    with open(path) as f:
        for r in csv.DictReader(f):
            m, lang, i = r["model"], r["lang"], int(r["id"])
            rec = (float(r["conf"]), int(r["correct"]))
            if lang == "eng":
                rows[m]["eng"][i].append(rec)
            elif TIER.get(lang, -1) in (0, 1, 2):
                rows[m]["afr"][i].append(rec)
    return rows


def crossfit_difficulty(rows, model, drop=None):
    """d[id] = mean English correctness of the other models, also excluding `drop`."""
    diff = defaultdict(list)
    for m2 in rows:
        if m2 == model or m2 == drop:
            continue
        for i, recs in rows[m2]["eng"].items():
            diff[i].extend(corr for _, corr in recs)
    return {i: float(np.mean(v)) for i, v in diff.items()}


def degrade_hardest(eng_by_id, sel_ids, difficulty, a_star, min_n=100):
    """Keep the hardest English id-blocks until pooled accuracy reaches a_star."""
    order = sorted(range(len(sel_ids)), key=lambda k: difficulty.get(sel_ids[k], 1.0))
    c, y = [], []
    for k in order:
        for cf, corr in eng_by_id.get(sel_ids[k], ()):
            c.append(cf)
            y.append(corr)
        if len(y) > min_n and np.mean(y) >= a_star:
            break
    return np.asarray(c, float), np.asarray(y, float)


def degrade_random(eng_by_id, sel_ids, a_star, rng):
    """Keep every incorrect record and a random subset of correct ones so that pooled
    accuracy equals a_star, without selecting on difficulty."""
    c, y = [], []
    for i in sel_ids:
        for cf, corr in eng_by_id.get(i, ()):
            c.append(cf)
            y.append(corr)
    c, y = np.asarray(c, float), np.asarray(y, float)
    if y.size == 0:
        return c, y
    corr_idx = np.where(y == 1)[0]
    inc_idx = np.where(y == 0)[0]
    n_inc = inc_idx.size
    if n_inc == 0 or a_star >= 1.0:
        return c, y
    # n_corr_keep / (n_inc + n_corr_keep) = a_star
    k = int(round(a_star / (1.0 - a_star) * n_inc))
    k = min(k, corr_idx.size)
    keep_corr = rng.choice(corr_idx, size=k, replace=False) if k < corr_idx.size else corr_idx
    keep = np.concatenate([inc_idx, keep_corr])
    return c[keep], y[keep]


def sep(c, y):
    c, y = np.asarray(c, float), np.asarray(y, float)
    if (y == 1).sum() == 0 or (y == 0).sum() == 0:
        return np.nan
    return float(c[y == 1].mean() - c[y == 0].mean())


def point_crossfit(eng_by_id, afr_by_id, difficulty):
    ids = list(set(eng_by_id) & set(afr_by_id))
    ac, ay = pool(afr_by_id, ids)
    a_star = float(ay.mean())
    ec, ey = degrade_hardest(eng_by_id, ids, difficulty, a_star)
    return dict(a_star=a_star, au_afr=auroc(ac, ay), au_deg=auroc(ec, ey),
                ec_afr=ece(ac, ay), ec_deg=ece(ec, ey),
                sep_afr=sep(ac, ay), sep_deg=sep(ec, ey),
                dAUROC=auroc(ac, ay) - auroc(ec, ey), dECE=ece(ac, ay) - ece(ec, ey))


def boot_random(eng_by_id, afr_by_id, n_boot, rng):
    ids = np.array(sorted(set(eng_by_id) & set(afr_by_id)))
    n = len(ids)
    dau, dec = [], []
    for _ in range(n_boot):
        draw = list(ids[rng.integers(0, n, n)])
        ac, ay = pool(afr_by_id, draw)
        if ay.size == 0 or ay.min() == ay.max():
            continue
        a_star = float(ay.mean())
        ec, ey = degrade_random(eng_by_id, draw, a_star, rng)
        if ey.size == 0 or ey.min() == ey.max():
            continue
        dau.append(auroc(ac, ay) - auroc(ec, ey))
        dec.append(ece(ac, ay) - ece(ec, ey))
    return np.asarray(dau), np.asarray(dec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", default="")
    args = ap.parse_args()
    rows = load(args.csv)
    models = sorted(rows)
    rng = np.random.default_rng(args.seed)

    print(f"# matched-accuracy robustness  task={args.task or args.csv}")
    print(f"# models ({len(models)}): {models}\n")

    pts = {m: point_crossfit(rows[m]["eng"], rows[m]["afr"], crossfit_difficulty(rows, m))
           for m in models}
    dsep = np.array([pts[m]["sep_afr"] - pts[m]["sep_deg"] for m in models])
    dau = np.array([pts[m]["dAUROC"] for m in models])

    print("## (A) Selection-bias bound: regress per-cell ΔAUROC on Δsep")
    b1, b0 = np.polyfit(dsep, dau, 1)
    r = float(np.corrcoef(dsep, dau)[0, 1])
    # Bootstrap over models for the intercept CI.
    bi = []
    for _ in range(5000):
        idx = rng.integers(0, len(models), len(models))
        if np.ptp(dsep[idx]) < 1e-9:
            continue
        _, ic = np.polyfit(dsep[idx], dau[idx], 1)
        bi.append(ic)
    lo, hi = np.quantile(bi, [0.025, 0.975])
    print(f"  ΔAUROC = {b0:+.3f} + {b1:+.2f}*Δsep   (r={r:+.2f}, n={len(models)} cells)")
    print(f"  intercept (ΔAUROC at Δsep=0) = {b0:+.3f}  95% CI [{lo:+.3f},{hi:+.3f}]\n")

    print("## (B) Leave-one-donor-out cross-fit (ΔAUROC spread per evaluated model)")
    print(f"  {'model':22} {'full':>7}  {'LOO min':>8} {'LOO max':>8}  {'range':>6}")
    loo_pool = []
    for m in models:
        vals = []
        for drop in models:
            if drop == m:
                continue
            d = crossfit_difficulty(rows, m, drop=drop)
            vals.append(point_crossfit(rows[m]["eng"], rows[m]["afr"], d)["dAUROC"])
        vals = np.array(vals)
        loo_pool.append(vals.mean())
        print(f"  {m[:22]:22} {pts[m]['dAUROC']:+7.3f}  {vals.min():+8.3f} {vals.max():+8.3f}  {np.ptp(vals):6.3f}")
    print(f"  pooled ΔAUROC (full cross-fit) = {dau.mean():+.3f}; "
          f"LOO pooled mean = {np.mean(loo_pool):+.3f}\n")

    print("## (C) Random-accuracy match (keep all wrong + random subset of correct; not difficulty-matched)")
    print(f"  {'model':22} {'xfit dAUROC':>12} {'rand dAUROC':>12} | {'xfit dECE':>10} {'rand dECE':>10}")
    rand_au_pool, rand_ec_pool, xfit_au_pool = [], [], []
    for m in models:
        rau, rec = boot_random(rows[m]["eng"], rows[m]["afr"], args.n_boot,
                               np.random.default_rng(args.seed + 7 * (models.index(m) + 1)))
        rand_au_pool.append(rau.mean())
        rand_ec_pool.append(rec.mean())
        xfit_au_pool.append(pts[m]["dAUROC"])
        print(f"  {m[:22]:22} {pts[m]['dAUROC']:+12.3f} "
              f"{rau.mean():+8.3f}[{np.quantile(rau,.025):+.2f},{np.quantile(rau,.975):+.2f}] | "
              f"{pts[m]['dECE']:+10.3f} {rec.mean():+10.3f}")
    print(f"\n  pooled: cross-fit ΔAUROC {np.mean(xfit_au_pool):+.3f}  vs  "
          f"random-match ΔAUROC {np.mean(rand_au_pool):+.3f}")
    print(f"          random-match ΔECE {np.mean(rand_ec_pool):+.3f}")


if __name__ == "__main__":
    main()
