#!/usr/bin/env python3
"""Accuracy and AUROC within metabench difficulty deciles, English against African.

AfriMMLU with token-probability confidence. Per model and decile, dacc and dau are the African
minus English accuracy and AUROC; the report relates dau to dacc across model-decile cells.

    python -m scripts.within_decile_accuracy
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from africal.metrics import auroc
from scripts.reference_set_sensitivity import N_DECILES, load_difficulty_csv

A = "results/analysis"
ACC_TOL = 0.10


def decile_cells(items, difficulty):
    """One row per model and decile: English and African accuracy and AUROC and differences."""
    diff = pd.Series(difficulty, name="difficulty")
    diff = diff[diff.index.isin(items.id.unique())]
    dec = pd.DataFrame({"id": diff.index,
                        "dec": pd.qcut(diff.rank(method="first"), N_DECILES, labels=False).values})
    d = items.merge(dec, on="id")
    d["grp"] = np.where(d.lang == "eng", "eng", "afr")
    rows = []
    for (m, k, g), x in d.groupby(["model", "dec", "grp"]):
        rows.append((m, k, g, x.correct.mean(), auroc(x.conf, x.correct)))
    r = pd.DataFrame(rows, columns=["model", "dec", "grp", "acc", "auroc"])
    p = r.pivot_table(index=["model", "dec"], columns="grp", values=["acc", "auroc"])
    p.columns = ["acc_afr", "acc_eng", "au_afr", "au_eng"]
    p = p.reset_index()
    p["dacc"] = p.acc_afr - p.acc_eng
    p["dau"] = p.au_afr - p.au_eng
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", default=f"{A}/items_cap7_afrimmlu_tp.csv")
    ap.add_argument("--difficulty-csv",
                    default=f"{A}/metabench/difficulty_metabench_all.csv")
    ap.add_argument("--out", default=f"{A}/within_decile_accuracy/report.txt")
    args = ap.parse_args()

    p = decile_cells(pd.read_csv(args.csv), load_difficulty_csv(args.difficulty_csv))
    q = p.dropna()
    slope_intercept = np.polyfit(q.dacc, q.dau, 1)
    a = q.dacc - q.groupby("model").dacc.transform("mean")
    b = q.dau - q.groupby("model").dau.transform("mean")
    near = q[q.dacc.abs() < ACC_TOL]
    means = p.groupby("dec")[["acc_eng", "acc_afr", "au_eng", "au_afr", "dacc", "dau"]].mean()

    lines = [
        "dacc = acc_afr - acc_eng; dau = au_afr - au_eng; deciles from easiest to hardest",
        "",
        "Mean over models per decile",
        means.round(3).to_string(),
        "",
        f"mean dau over model-decile cells: {p.dau.mean()}",
        f"cells with both AUROCs defined: {len(q)}",
        f"correlation of dacc and dau: {np.corrcoef(q.dacc, q.dau)[0, 1]}",
        f"least-squares slope, intercept of dau on dacc: {slope_intercept}",
        f"within-model slope: {(a * b).sum() / (a ** 2).sum()}",
        "",
        "Cells where English and African accuracy differ by less than a tenth",
        near[["model", "dec", "acc_eng", "acc_afr", "dau"]].round(3).to_string(index=False),
        f"mean dau over these cells: {near.dau.mean()}",
    ]
    report = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write(report)
    print(report, end="")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
