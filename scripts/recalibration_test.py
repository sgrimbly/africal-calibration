#!/usr/bin/env python3
"""Post-hoc Platt scaling per (model, language) cell and its effect on the English-African gap.

Per (model, language) cell, fits Platt scaling on even ids and evaluates on odd ids. The
slope is parameterised as exp(theta) so the map is strictly increasing: AUROC and C2MR
cannot change, only ECE. (An unconstrained fit gives some near-chance cells a negative slope
and reverses their ranking; a hard a >= 0 bound collapses boundary cells to a constant.)
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from africal.metrics import auroc, coverage_to_match_risk, expected_calibration_error
from africal.languages import TIER

# Clip at the float64 edge: a coarser clip maps distinct near-1 confidences to the same
# logit and creates ties.
EPS = 1e-15


def load(path):
    rows = defaultdict(list)  # (model,lang) -> [(id,conf,correct)]
    with open(path) as f:
        for r in csv.DictReader(f):
            rows[(r["model"], r["lang"])].append((int(r["id"]), float(r["conf"]), int(r["correct"])))
    return rows


def platt_fit(p, y):
    """(a, b) minimising the NLL of y ~ sigmoid(a*logit(p) + b), with a = exp(theta) > 0."""
    z = np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))

    def nll(tb):
        theta, b = tb
        q = np.clip(expit(np.exp(theta) * z + b), 1e-12, 1 - 1e-12)
        return -(y * np.log(q) + (1 - y) * np.log(1 - q)).mean()
    r = minimize(nll, [0.0, 0.0], method="L-BFGS-B",
                 bounds=[(-20.0, 10.0), (None, None)])
    return np.exp(r.x[0]), r.x[1]


def platt_apply(p, ab):
    a, b = ab
    z = np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))
    return expit(a * z + b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/analysis/items_cap7_afrimmlu_tp.csv")
    args = ap.parse_args()
    cells = load(args.csv)
    models = sorted({m for (m, lang) in cells})

    rec = {}  # (model, lang) -> pre/post metrics on the odd-id split
    for (m, lang), items in cells.items():
        fit = [(c, y) for (i, c, y) in items if i % 2 == 0]
        ev = [(c, y) for (i, c, y) in items if i % 2 == 1]
        if len(fit) < 20 or len(ev) < 20:
            continue
        pf = np.array([c for c, _ in fit])
        yf = np.array([y for _, y in fit], float)
        pe = np.array([c for c, _ in ev])
        ye = np.array([y for _, y in ev], float)
        ab = platt_fit(pf, yf)
        pe_cal = platt_apply(pe, ab)
        rec[(m, lang)] = {
            "acc": ye.mean(),
            "ece_pre": expected_calibration_error(pe, ye, adaptive=True),
            "ece_post": expected_calibration_error(pe_cal, ye, adaptive=True),
            "auroc_pre": auroc(pe, ye), "auroc_post": auroc(pe_cal, ye),
            "pe": pe, "pe_cal": pe_cal, "ye": ye,
        }

    def grp(tiers, key):
        vals = [v[key] for (_, lang), v in rec.items() if TIER[lang] in tiers]
        return float(np.mean(vals)) if vals else float("nan")

    print(f"# recalibration test: {args.csv}")
    print(f"# {len(rec)} cells, {len(models)} models, Platt per (model,lang), fit/eval split by id parity\n")
    print(f"{'group':10} {'ECE pre':>8} {'ECE post':>9} {'AUROC pre':>10} {'AUROC post':>11}")
    for name, tiers in [("English", {5}), ("African", {0, 1, 2})]:
        print(f"{name:10} {grp(tiers, 'ece_pre'):>8.3f} {grp(tiers, 'ece_post'):>9.3f} "
              f"{grp(tiers, 'auroc_pre'):>10.3f} {grp(tiers, 'auroc_post'):>11.3f}")
    eng_ece_pre = grp({5}, 'ece_pre')
    afr_ece_pre = grp({0, 1, 2}, 'ece_pre')
    eng_ece_post = grp({5}, 'ece_post')
    afr_ece_post = grp({0, 1, 2}, 'ece_post')
    print(f"\nEnglish-African ECE gap:  pre {afr_ece_pre-eng_ece_pre:+.3f}  ->  post {afr_ece_post-eng_ece_post:+.3f}")

    # African C2MR at each model's English full-coverage risk, before and after the map.
    c2mr_pre, c2mr_post = [], []
    for m in models:
        eng = rec.get((m, "eng"))
        if not eng:
            continue
        budget_pre = 1 - eng["ye"].mean()
        for (mm, lang), v in rec.items():
            if mm != m or TIER[lang] == 5:
                continue
            c2mr_pre.append(coverage_to_match_risk(v["pe"], v["ye"], budget_pre))
            c2mr_post.append(coverage_to_match_risk(v["pe_cal"], v["ye"], budget_pre))
    print(f"African C2MR (mean):      pre {np.mean(c2mr_pre):.3f}  ->  post {np.mean(c2mr_post):.3f}")


if __name__ == "__main__":
    main()
