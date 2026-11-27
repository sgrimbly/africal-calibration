#!/usr/bin/env python3
"""Positivity / overlap diagnostic for the matched-difficulty contrast.

English is degraded to the African accuracy by keeping its hardest items (cross-fit
difficulty = mean English correctness of the other models, so larger means easier). Per
model and task this reports the share of the English pool kept, the share of African items
above the cutoff d_cut (no degraded-English support), and the histogram overlap of the two
difficulty distributions (1 = identical).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from africal.languages import TIER
from scripts.highacc_pooled import crossfit_difficulty, load_cells


def afr_pool(cells, model, min_acc=None):
    """afr[id] = the model's records pooled over African languages (optionally only those
    with accuracy >= min_acc)."""
    afr = defaultdict(list)
    for (m2, l2), byid in cells.items():
        if m2 == model and l2 != "eng" and TIER.get(l2, -1) in (0, 1, 2):
            if min_acc is not None and np.mean([c for recs in byid.values() for _, c in recs]) < min_acc:
                continue
            for i, recs in byid.items():
                afr[i].extend(recs)
    return afr


def degrade(eng_byid, ids, difficulty, a_star, min_n=100):
    order = sorted(ids, key=lambda i: difficulty.get(i, 1.0))
    y, kept = [], []
    for i in order:
        for _, corr in eng_byid.get(i, ()):
            y.append(corr)
        kept.append(i)
        if len(y) > min_n and np.mean(y) >= a_star:
            break
    d_cut = max((difficulty.get(i, 1.0) for i in kept), default=1.0)
    return kept, d_cut


def diag(path, task, hi_acc_only=False):
    cells = load_cells(path)
    models = sorted({m for (m, lang) in cells if lang == "eng"})
    print(f"\n## {task}{'  (high-accuracy African cells only)' if hi_acc_only else ''}")
    print(f"  {'model':24} {'aAfr':>5} {'aEng':>5} {'engKept':>7} {'violAfr':>7} {'diffOvlp':>8}")
    rows = []
    bins = np.linspace(0, 1, 11)
    for m in models:
        eng_byid = cells[(m, "eng")]
        afr = afr_pool(cells, m, 0.60 if hi_acc_only else None)
        diff = crossfit_difficulty(cells, m)
        ids = sorted(set(eng_byid) & set(afr))
        if not ids:
            continue
        a_afr = float(np.mean([c for i in ids for _, c in afr[i]]))
        a_eng = float(np.mean([c for i in ids for _, c in eng_byid[i]]))
        if a_afr >= a_eng:
            continue  # no degradation needed / inverted
        kept, d_cut = degrade(eng_byid, ids, diff, a_afr)
        frac_kept = len(kept) / len(ids)
        viol = float(np.mean([1.0 if diff.get(i, 1.0) > d_cut else 0.0 for i in ids]))
        ha, _ = np.histogram([diff.get(i, 1.0) for i in ids], bins=bins)
        hk, _ = np.histogram([diff.get(i, 1.0) for i in kept], bins=bins)
        pa = ha / ha.sum()
        pk = hk / hk.sum() if hk.sum() else hk
        ovlp = float(np.minimum(pa, pk).sum())
        rows.append((a_afr, a_eng, frac_kept, viol, ovlp))
        print(f"  {m[:24]:24} {a_afr:.3f} {a_eng:.3f} {frac_kept:7.2f} {viol:7.2f} {ovlp:8.2f}")
    if rows:
        a = np.array(rows)
        print(f"  {'pooled':24} {a[:,0].mean():.3f} {a[:,1].mean():.3f} "
              f"{a[:,2].mean():7.2f} {a[:,3].mean():7.2f} {a[:,4].mean():8.2f}")
    return rows


def main():
    print("# Positivity / overlap diagnostic for the matched-difficulty contrast")
    print("# engKept: share of the English pool kept; violAfr: share of African items with no")
    print("# degraded-English support; diffOvlp: difficulty-distribution overlap (1=identical)")
    diag("results/analysis/items_lad10_afrimmlu_tp.csv", "AfriMMLU (IrokoBench)")
    diag("results/analysis/items_capable_afrixnli_tp.csv", "AfriXNLI (IrokoBench)")
    diag("results/analysis/items_belebele_tp.csv", "Belebele (pooled African)")
    diag("results/analysis/items_belebele_tp.csv", "Belebele", hi_acc_only=True)


if __name__ == "__main__":
    main()
