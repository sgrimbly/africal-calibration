#!/usr/bin/env python3
"""Accuracy -> AUROC slope produced by softmax geometry alone, compared with the observed cells.

Simulates a K-option MCQ scorer with Gaussian logits (gold ~ N(mu, 1), distractors ~ N(0, 1),
confidence = max softmax), sweeps mu to trace the AUROC implied at each accuracy, and compares
the observed (model, language) cells with that curve: slopes over the observed accuracy range
and the mean deviation of observed AUROC from the null.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict

import numpy as np

from africal.metrics import auroc


def null_curve(K, n=40000, seed=0):
    """Return (accuracy[], auroc[]) traced by sweeping the correct-option logit mean."""
    rng = np.random.default_rng(seed)
    accs, aus = [], []
    for mu in np.linspace(-0.3, 4.5, 50):
        logits = rng.normal(0, 1, size=(n, K))
        logits[:, 0] += mu  # option 0 is the gold answer
        z = logits - logits.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        pred = p.argmax(1)
        conf = p.max(1)
        correct = (pred == 0).astype(int)
        a = correct.mean()
        if 0.22 < a < 0.985:
            accs.append(a)
            aus.append(auroc(conf, correct))
    order = np.argsort(accs)
    return np.array(accs)[order], np.array(aus)[order]


def cells(path):
    agg = defaultdict(lambda: [[], []])
    with open(path) as f:
        for r in csv.DictReader(f):
            agg[(r["model"], r["lang"])][0].append(float(r["conf"]))
            agg[(r["model"], r["lang"])][1].append(int(r["correct"]))
    return [(float(np.mean(y)), auroc(c, y)) for (c, y) in
            ([v[0], v[1]] for v in agg.values()) if len(y) >= 30]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/analysis/items_lad10_afrimmlu_tp.csv")
    ap.add_argument("-K", type=int, default=4, help="options per item (AfriMMLU=4, AfriXNLI=3)")
    args = ap.parse_args()

    na, nu = null_curve(args.K)
    obs = cells(args.csv)
    ox = np.array([a for a, _ in obs])
    oy = np.array([u for _, u in obs])

    lo, hi = ox.min(), ox.max()
    m = (na >= lo) & (na <= hi)
    null_slope = np.polyfit(na[m], nu[m], 1)[0]
    obs_slope = np.polyfit(ox, oy, 1)[0]
    null_at_obs = np.interp(ox, na, nu)
    dev = oy - null_at_obs

    print(f"# null-model check ({args.csv}, K={args.K})")
    print(f"  null AUROC range over [{lo:.2f},{hi:.2f}]: {np.interp(lo,na,nu):.3f} -> {np.interp(hi,na,nu):.3f}")
    print(f"  null slope                   = {null_slope:+.3f}")
    print(f"  observed slope               = {obs_slope:+.3f}")
    print(f"  mean observed - null AUROC   = {dev.mean():+.3f}  (sd {dev.std():.3f}, n={len(obs)})")
    frac_above = float((dev > 0).mean())
    print(f"  fraction of cells above null = {frac_above:.2f}")


if __name__ == "__main__":
    main()
