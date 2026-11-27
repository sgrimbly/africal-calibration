#!/usr/bin/env python3
"""High-accuracy Belebele cells (App. C(iv)).

For every African cell with accuracy >= 0.60, compare it with the same model's English
degraded to that accuracy; then check that English cross-fitted difficulty predicts
African per-item correctness (Spearman per model).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

from africal.languages import TIER
from scripts.highacc_pooled import crossfit_difficulty, load_cells, matched_cell, qualifying_cells


def boot_dauroc(eng_byid, afr_byid, difficulty, n_boot, rng):
    """Id-clustered bootstrap replicates of dAUROC for one cell."""
    ids = np.array(sorted(set(eng_byid) & set(afr_byid)))
    n = len(ids)
    dau = []
    for _ in range(n_boot):
        r = matched_cell(eng_byid, afr_byid, difficulty, list(ids[rng.integers(0, n, n)]))
        if r:
            dau.append(r["dAUROC"])
    return np.asarray(dau)


def main():
    path = "results/analysis/items_belebele_tp.csv"
    cells = load_cells(path)

    print("# High-accuracy matched test (Belebele, per high-accuracy African cell)")
    print("# each cell is compared with the same model's English degraded to the cell's accuracy\n")
    hi = qualifying_cells(cells, 0.60)

    print(f"  {'cell':32} {'aAfr':>5} {'aEngDeg':>7} {'Δsep':>6} {'ΔAUROC [95% CI]':>22} {'ΔECE':>7}")
    pooled_au, pooled_ec = [], []
    for k, (a, m, lang) in enumerate(hi):
        eng_byid = cells[(m, "eng")]
        afr_byid = cells[(m, lang)]
        diff = crossfit_difficulty(cells, m)
        ids = sorted(set(eng_byid) & set(afr_byid))
        pt = matched_cell(eng_byid, afr_byid, diff, ids)
        dau = boot_dauroc(eng_byid, afr_byid, diff, 1000, np.random.default_rng(k))
        lo, hi95 = np.quantile(dau, [0.025, 0.975])
        pooled_au.append(pt["dAUROC"])
        pooled_ec.append(pt["dECE"])
        print(f"  {m[:18]+'/'+lang:32} {pt['a_star']:.3f} {pt['eng_deg']:7.3f} {pt['dsep']:+6.3f} "
              f"{pt['dAUROC']:+.3f} [{lo:+.3f},{hi95:+.3f}]   {pt['dECE']:+.3f}")
    print(f"\n  pooled over {len(hi)} high-acc cells: mean ΔAUROC {np.mean(pooled_au):+.3f}  "
          f"mean ΔECE {np.mean(pooled_ec):+.3f}")
    print(f"  mean a* {np.mean([a for a,_,_ in hi]):.3f}")

    print("\n# Spearman correlation of cross-fit English difficulty with African correctness")
    for label, p in [("AfriMMLU", "results/analysis/items_lad10_afrimmlu_tp.csv"),
                     ("Belebele", path)]:
        cc = load_cells(p)
        models = sorted({m for (m, lang) in cc if lang == "eng"})
        rs = []
        for m in models:
            diff = crossfit_difficulty(cc, m)
            # African per-item correctness for this model, pooled across languages.
            afr = defaultdict(list)
            for (m2, l2), byid in cc.items():
                if m2 == m and l2 != "eng" and TIER.get(l2, -1) in (0, 1, 2):
                    for i, recs in byid.items():
                        afr[i].extend(c for _, c in recs)
            ids = [i for i in afr if i in diff]
            x = [diff[i] for i in ids]
            y = [np.mean(afr[i]) for i in ids]
            rs.append(spearmanr(x, y).correlation)
        rs = np.array([r for r in rs if not np.isnan(r)])
        print(f"  {label:9} Spearman(EngXfitDifficulty, AfrCorrectness) per model: "
              f"mean {rs.mean():+.2f}  range [{rs.min():+.2f},{rs.max():+.2f}]  (n={len(rs)} models)")


if __name__ == "__main__":
    main()
