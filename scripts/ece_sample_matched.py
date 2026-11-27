#!/usr/bin/env python3
"""Sample-size-matched ECE control for the matched-difficulty contrast.

Plug-in ECE is biased upward at small n, and the degraded-English pool is far smaller than
the African pool. This recomputes African ECE on id-block subsamples with the same row count
as the degraded-English pool and reports the size-matched dECE beside the full-sample and
debiased values.
"""
from __future__ import annotations

import argparse

import numpy as np

from africal.metrics import debiased_ece
from scripts import matched_robustness as mr


def ece_db(c, y):
    return debiased_ece(np.asarray(c, float), np.asarray(y, float), adaptive=True)


def subsample_ece(afr_by_id, ids, n_target, n_draws, rng):
    """Mean (plug-in, debiased) ECE over African id-block subsamples of ~n_target rows."""
    plug, db = [], []
    ids = list(ids)
    for _ in range(n_draws):
        rng.shuffle(ids)
        c, y = [], []
        for i in ids:
            for cf, corr in afr_by_id.get(i, ()):
                c.append(cf)
                y.append(corr)
            if len(y) >= n_target:
                break
        c, y = np.asarray(c, float), np.asarray(y, float)
        if y.size == 0 or y.min() == y.max():
            continue
        plug.append(mr.ece(c, y))
        db.append(ece_db(c, y))
    return float(np.mean(plug)), float(np.std(plug)), float(np.mean(db))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--task", default="")
    ap.add_argument("--n-draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = mr.load(args.csv)
    models = sorted(rows)
    print(f"# sample-size-matched ECE control  task={args.task or args.csv}")
    print(f"# models ({len(models)}): {models}")
    print(f"# African pool subsampled (id blocks) to the degraded-English row count; {args.n_draws} draws/cell\n")
    print(f"  {'model':24} {'n_deg':>6} {'ECEafr':>7} {'ECEafr_sub':>10} {'ECEdeg':>7} "
          f"{'dECE_full':>9} {'dECE_szm':>9} | {'db_full':>8} {'db_szm':>8}")

    d_full, d_szm, db_full_p, db_szm_p = [], [], [], []
    for mi, m in enumerate(models):
        eng_by_id, afr_by_id = rows[m]["eng"], rows[m]["afr"]
        difficulty = mr.crossfit_difficulty(rows, m)
        ids = sorted(set(eng_by_id) & set(afr_by_id))
        ac, ay = mr.pool(afr_by_id, ids)
        a_star = float(ay.mean())
        ec, ey = mr.degrade_hardest(eng_by_id, ids, difficulty, a_star)
        n_deg = int(ey.size)
        e_afr, e_deg = mr.ece(ac, ay), mr.ece(ec, ey)
        db_afr, db_deg = ece_db(ac, ay), ece_db(ec, ey)
        sub_mean, sub_sd, sub_db = subsample_ece(
            afr_by_id, ids, n_deg, args.n_draws, np.random.default_rng(args.seed + 31 * (mi + 1)))
        dfull = e_afr - e_deg
        dszm = sub_mean - e_deg
        dbf = db_afr - db_deg
        dbs = sub_db - db_deg
        d_full.append(dfull)
        d_szm.append(dszm)
        db_full_p.append(dbf)
        db_szm_p.append(dbs)
        print(f"  {m[:24]:24} {n_deg:6d} {e_afr:7.3f} {sub_mean:7.3f}+-{sub_sd:.3f} {e_deg:7.3f} "
              f"{dfull:+9.3f} {dszm:+9.3f} | {dbf:+8.3f} {dbs:+8.3f}")

    print(f"\n  pooled (mean over cells): dECE full-sample {np.mean(d_full):+.3f}  ->  "
          f"size-matched {np.mean(d_szm):+.3f}")
    print(f"  pooled debiased:          dECE full-sample {np.mean(db_full_p):+.3f}  ->  "
          f"size-matched {np.mean(db_szm_p):+.3f}")
    n_neg = sum(1 for d in d_szm if d < 0)
    print(f"  sign: {n_neg}/{len(models)} cells keep dECE<0 under size matching.")


if __name__ == "__main__":
    main()
