#!/usr/bin/env python3
"""Translate-test against untranslated African and native English AfriMMLU questions.

Every translate-test model, on the question ids shared by every model and condition. The
equal-difficulty contrasts average the within-decile AUROC difference over metabench
difficulty deciles. Intervals come from an id bootstrap stratified by subject; each
difference is averaged over models.

    python -m scripts.translate_test_equal_difficulty --n-boot 2000
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from africal.metrics import auroc
from scripts.reference_set_sensitivity import (
    N_DECILES, assign_quantile_strata, load_difficulty_csv,
)

A = "results/analysis"
SEED = 20261106
LABELS = [
    "accuracy, translate-test - African",
    "AUROC, translate-test - African",
    "AUROC, translate-test - English",
    "AUROC, African - English",
    "equal-difficulty AUROC, translate-test - English",
    "equal-difficulty AUROC, African - English",
    "equal-difficulty AUROC, translate-test - African",
]


def shared_ids(native, tt):
    ids = set(tt.id)
    for frame in (native, tt):
        for _, g in frame.groupby(["model", "lang"]):
            ids &= set(g.id)
    return np.array(sorted(ids))


def index_rows(g, pos, n):
    """Rows of one model and condition sorted by id position, with each id's row range."""
    g = g[g.id.isin(pos)]
    p = g.id.map(pos).values
    order = np.argsort(p, kind="stable")
    p = p[order]
    return (g.conf.values[order], g.correct.values[order].astype(int),
            np.searchsorted(p, np.arange(n + 1)))


def contrasts(data, models, dec, draw):
    """Mean over models of each difference in LABELS, for one draw of id positions."""
    out = []
    for m in models:
        r = {}
        for k, (conf, correct, start) in data[m].items():
            idx = np.concatenate([np.arange(start[i], start[i + 1]) for i in draw])
            dd = np.concatenate([np.full(start[i + 1] - start[i], dec[i]) for i in draw])
            c, y = conf[idx], correct[idx]
            r[k + "_acc"] = y.mean()
            r[k + "_au"] = auroc(c, y)
            r[k + "_dec"] = np.array([auroc(c[dd == q], y[dd == q]) for q in range(N_DECILES)])
        ok = np.isfinite(r["tt_dec"]) & np.isfinite(r["afr_dec"]) & np.isfinite(r["eng_dec"])
        out.append([r["tt_acc"] - r["afr_acc"],
                    r["tt_au"] - r["afr_au"],
                    r["tt_au"] - r["eng_au"],
                    r["afr_au"] - r["eng_au"],
                    (r["tt_dec"] - r["eng_dec"])[ok].mean(),
                    (r["afr_dec"] - r["eng_dec"])[ok].mean(),
                    (r["tt_dec"] - r["afr_dec"])[ok].mean()])
    return np.mean(out, axis=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--native", default=f"{A}/items_lad10_afrimmlu_tp.csv")
    ap.add_argument("--tt", default=f"{A}/items_tt_afrimmlu.csv")
    ap.add_argument("--difficulty-csv",
                    default=f"{A}/metabench/difficulty_metabench_all.csv")
    ap.add_argument("--subjects", default=f"{A}/afrimmlu_id_subject.csv")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default=f"{A}/translate_test_equal_difficulty/report_b2000.txt")
    args = ap.parse_args()

    native = pd.read_csv(args.native)
    tt = pd.read_csv(args.tt)
    difficulty = load_difficulty_csv(args.difficulty_csv)
    subject = pd.read_csv(args.subjects).set_index("id")["subject"]

    models = sorted(tt.model.unique())
    native = native[native.model.isin(models)]
    ids = shared_ids(native, tt)
    n = len(ids)
    pos = {i: k for k, i in enumerate(ids)}
    dec = assign_quantile_strata([difficulty[i] for i in ids], N_DECILES, seed=SEED)
    sub = subject.loc[ids].values
    groups = [np.nonzero(sub == s)[0] for s in np.unique(sub)]

    data = {}
    for m in models:
        own = native[native.model == m]
        data[m] = {"tt": index_rows(tt[tt.model == m], pos, n),
                   "afr": index_rows(own[own.lang != "eng"], pos, n),
                   "eng": index_rows(own[own.lang == "eng"], pos, n)}

    point = contrasts(data, models, dec, np.arange(n))
    rng = np.random.default_rng(SEED)
    boot = np.array([
        contrasts(data, models, dec, np.concatenate([rng.choice(g, len(g)) for g in groups]))
        for _ in range(args.n_boot)
    ])

    lines = ["Translate-test against untranslated African and English AfriMMLU questions",
             f"shared question ids: {n}",
             "mean over models; point estimate [bootstrap percentile interval]",
             "equal-difficulty: mean within-decile AUROC difference over deciles where "
             "all three AUROCs are defined",
             ""]
    for i, label in enumerate(LABELS):
        lo, hi = np.percentile(boot[:, i], 2.5), np.percentile(boot[:, i], 97.5)
        lines.append(f"{label:<50} {point[i]:+.3f} [{lo:+.3f},{hi:+.3f}]")
    report = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write(report)
    print(report, end="")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
