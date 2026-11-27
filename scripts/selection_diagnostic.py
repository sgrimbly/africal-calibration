#!/usr/bin/env python3
"""Selection-artefact diagnostic for the matched-accuracy contrast on AfriMMLU.

Degrading English to its hardest items may select items with compressed confidence, lowering
English AUROC and favouring African. Per model, this compares the separation
mean(conf|correct) - mean(conf|incorrect) of degraded English and African at matched accuracy,
and correlates the model's own English correctness with the cross-fit difficulty.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict

import numpy as np

from africal.languages import TIER
from africal.metrics import auroc
from scripts.matched_accuracy_bootstrap import crossfit_difficulty
from scripts.matched_robustness import degrade_hardest


def load(path):
    rows = defaultdict(lambda: {"eng": defaultdict(list), "afr": []})
    with open(path) as f:
        for r in csv.DictReader(f):
            m, lang = r["model"], r["lang"]
            rec = (float(r["conf"]), int(r["correct"]))
            if lang == "eng":
                rows[m]["eng"][int(r["id"])].append(rec)
            elif TIER.get(lang, -1) in (0, 1, 2):
                rows[m]["afr"].append(rec)
    return rows


def sep_stats(c, y):
    c, y = np.asarray(c, float), np.asarray(y, int)
    cc, ci = c[y == 1], c[y == 0]
    if len(cc) < 2 or len(ci) < 2:
        return None
    return {"auroc": auroc(c, y), "sep": float(cc.mean() - ci.mean()),
            "sd_correct": float(cc.std()), "sd_incorrect": float(ci.std()), "n": len(y)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/analysis/items_lad10_afrimmlu_tp.csv")
    args = ap.parse_args()
    rows = load(args.csv)
    models = sorted(rows)

    print(f"# selection-artefact diagnostic ({args.csv})")
    print("# conditional separation: degraded-English vs African at matched accuracy")
    print(f"  {'model':22} {'a*':>5} | {'sep_engDeg':>10} {'sep_Afr':>8} {'Δsep':>7} | "
          f"{'AU_engDeg':>9} {'AU_Afr':>7} {'ΔAUROC':>7} | {'leak r':>7}")
    rows_out = []
    for m in models:
        eng_by_id = rows[m]["eng"]
        afr = rows[m]["afr"]
        a_star = float(np.mean([y for _, y in afr]))
        d = crossfit_difficulty(rows, m)
        ec, ey = degrade_hardest(eng_by_id, list(eng_by_id), d, a_star)
        eng_deg = sep_stats(ec, ey)
        afr_s = sep_stats([c for c, _ in afr], [y for _, y in afr])
        # Leakage: correlation of the model's own English correctness with donor difficulty.
        own = {i: np.mean([c for _, c in recs]) for i, recs in eng_by_id.items()}
        ids = [i for i in own if i in d]
        leak = float(np.corrcoef([own[i] for i in ids], [d[i] for i in ids])[0, 1])
        dsep = afr_s["sep"] - eng_deg["sep"]
        dau = afr_s["auroc"] - eng_deg["auroc"]
        rows_out.append((m, dsep, dau, eng_deg, afr_s, leak))
        print(f"  {m[:22]:22} {a_star:5.3f} | {eng_deg['sep']:10.3f} {afr_s['sep']:8.3f} "
              f"{dsep:+7.3f} | {eng_deg['auroc']:9.3f} {afr_s['auroc']:7.3f} {dau:+7.3f} | {leak:7.3f}")

    dseps = np.array([r[1] for r in rows_out])
    daus = np.array([r[2] for r in rows_out])
    leaks = np.array([r[5] for r in rows_out])
    print(f"\n  pooled: Δsep (Afr - engDeg) mean {dseps.mean():+.3f}  "
          f"ΔAUROC mean {daus.mean():+.3f}  cross-fit leakage r mean {leaks.mean():.2f}")
    print(f"  corr(Δsep, ΔAUROC) across models = {np.corrcoef(dseps, daus)[0,1]:+.2f}")


if __name__ == "__main__":
    main()
