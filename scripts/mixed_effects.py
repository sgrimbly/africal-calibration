#!/usr/bin/env python3
"""Mixed-effects check of the AUROC ~ accuracy slope on AfriMMLU (model x language) cells.

Refits the slope with a random intercept for language, and separately for model, and prints
it beside the plain OLS slope. An is_african term is left out on purpose: it is collinear
with accuracy because the two accuracy ranges barely overlap.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from africal.metrics import auroc


def cells(path):
    agg = defaultdict(lambda: [[], []])
    with open(path) as f:
        for r in csv.DictReader(f):
            agg[(r["model"], r["lang"])][0].append(float(r["conf"]))
            agg[(r["model"], r["lang"])][1].append(int(r["correct"]))
    out = []
    for (m, lang), (c, y) in agg.items():
        if len(y) < 30:
            continue
        out.append({"model": m, "lang": lang, "acc": float(np.mean(y)),
                    "auroc": auroc(c, y), "african": int(lang != "eng")})
    return out


def fit_mixed(data, group_key, label):
    df = pd.DataFrame(data)
    md = smf.mixedlm("auroc ~ acc", df, groups=df[group_key])
    mf = md.fit(method="lbfgs", reml=True)
    slope = mf.params["acc"]
    se = mf.bse["acc"]
    lo, hi = slope - 1.96 * se, slope + 1.96 * se
    print(f"  {label:34} slope={slope:+.3f}  SE={se:.3f}  95% CI [{lo:+.3f},{hi:+.3f}]  "
          f"(groups={group_key}, n={len(df)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/analysis/items_lad10_afrimmlu_tp.csv")
    args = ap.parse_args()
    data = cells(args.csv)
    afr = [d for d in data if d["african"]]

    x = np.array([d["acc"] for d in data])
    y = np.array([d["auroc"] for d in data])
    b_all = np.polyfit(x, y, 1)[0]
    xa = np.array([d["acc"] for d in afr])
    ya = np.array([d["auroc"] for d in afr])
    b_afr = np.polyfit(xa, ya, 1)[0]

    print(f"# mixed-effects robustness of the AUROC~accuracy slope ({args.csv})")
    print(f"  {'OLS (all cells, no clustering)':34} slope={b_all:+.3f}  (n={len(data)})")
    print(f"  {'OLS (African cells only)':34} slope={b_afr:+.3f}  (n={len(afr)})")
    print("  --- linear mixed models (random intercept) ---")
    fit_mixed(data, "lang", "all cells, RE=language")
    fit_mixed(data, "model", "all cells, RE=model")
    fit_mixed(afr, "lang", "African cells, RE=language")
    fit_mixed(afr, "model", "African cells, RE=model")


if __name__ == "__main__":
    main()
