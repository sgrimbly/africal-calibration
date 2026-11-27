#!/usr/bin/env python3
"""Compare accuracy-control specifications for the matched contrast on one shared id set.

Specifications: raw (no control), adaptive hard-tail (primary), outer cross-fit (a held-out
item's own outcome cannot decide its selection) and random accuracy matching (a negative
control, not difficulty-matched). Every pooled bootstrap uses the same question-id draw per
replicate and averages across models within the replicate.
"""
from __future__ import annotations

import argparse

import numpy as np

from africal.metrics import auroc
from scripts import matched_accuracy_bootstrap as matched
from scripts.matched_robustness import degrade_random, ece


def contrast(eng_by_id, afr_by_id, ids, rng=None):
    """African minus English on `ids`: all English rows if rng is None, otherwise English
    accuracy-matched by dropping random correct rows."""
    ac, ay = matched.pool(afr_by_id, ids)
    if ay.size == 0 or len(np.unique(ay)) < 2:
        return None
    if rng is None:
        ec, ey = matched.pool(eng_by_id, ids)
    else:
        ec, ey = degrade_random(eng_by_id, ids, float(ay.mean()), rng)
    if ey.size == 0 or len(np.unique(ey)) < 2:
        return None
    return {"dAUROC": auroc(ac, ay) - auroc(ec, ey), "dECE": ece(ac, ay) - ece(ec, ey),
            "acc_gap": float(ey.mean() - ay.mean()), "n_eng": int(ey.size)}


def intervals(samples):
    """Return the 90% and 95% percentile intervals of the bootstrap samples."""
    values = np.asarray(samples, dtype=float)
    return np.quantile(values, [0.05, 0.95]), np.quantile(values, [0.025, 0.975])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--task", default="")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--fold-seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = matched.load(args.csv)
    models = sorted(rows)
    shared = None
    for model in models:
        model_ids = set(rows[model]["eng"]) & set(rows[model]["afr"])
        shared = model_ids if shared is None else shared & model_ids
    ids = np.asarray(sorted(shared), dtype=int)

    difficulties = {model: matched.crossfit_difficulty(rows, model) for model in models}
    fold_map = matched.make_fold_map(ids, args.n_folds, args.fold_seed)

    def evaluate(model, draw, mode, random_rng=None):
        eng, afr = rows[model]["eng"], rows[model]["afr"]
        if mode == "raw":
            return contrast(eng, afr, draw)
        if mode == "random":
            return contrast(eng, afr, draw, random_rng)
        return matched.contrast(
            eng, afr, draw, difficulties[model], mode, fold_map, args.n_folds
        )

    modes = ["raw", "adaptive", "outer-crossfit", "random"]
    point_results = {mode: [] for mode in modes}
    point_rng = np.random.default_rng(args.seed + 999)
    for mode in modes:
        for model in models:
            result = evaluate(model, list(ids), mode, point_rng)
            if result is not None:
                point_results[mode].append(result)

    bootstrap = {mode: {"dAUROC": [], "dECE": []} for mode in modes}
    rng = np.random.default_rng(args.seed)
    for _ in range(args.n_boot):
        draw = list(ids[rng.integers(0, len(ids), len(ids))])
        for mode in modes:
            per_model = []
            for model in models:
                result = evaluate(model, draw, mode, rng)
                if result is not None:
                    per_model.append(result)
            if per_model:
                bootstrap[mode]["dAUROC"].append(
                    float(np.mean([result["dAUROC"] for result in per_model]))
                )
                bootstrap[mode]["dECE"].append(
                    float(np.mean([result["dECE"] for result in per_model]))
                )

    lines = [
        "# Accuracy-control specification comparison",
        f"task={args.task or args.csv}",
        f"models ({len(models)}): {models}",
        f"shared question ids={len(ids)}; B={args.n_boot}; seed={args.seed}",
        f"outer crossfit={args.n_folds} folds; fold seed={args.fold_seed}",
        "random: English accuracy-matched by dropping random correct rows (not difficulty-matched)",
        "",
        "specification | mean acc gap (Eng-Afr) | max |gap| | mean nEng | "
        "dAUROC point [90%; 95%] | dECE point [90%; 95%]",
    ]
    for mode in modes:
        points = point_results[mode]
        point_au = float(np.mean([result["dAUROC"] for result in points]))
        point_ec = float(np.mean([result["dECE"] for result in points]))
        au90, au95 = intervals(bootstrap[mode]["dAUROC"])
        ec90, ec95 = intervals(bootstrap[mode]["dECE"])
        mean_gap = float(np.mean([result["acc_gap"] for result in points]))
        max_gap = max(abs(result["acc_gap"]) for result in points)
        mean_n = float(np.mean([result["n_eng"] for result in points]))
        lines.append(
            f"{mode} | {mean_gap:+.3f} | {max_gap:.3f} | {mean_n:.1f} | "
            f"{point_au:+.3f} [{au90[0]:+.3f},{au90[1]:+.3f}; "
            f"{au95[0]:+.3f},{au95[1]:+.3f}] | "
            f"{point_ec:+.3f} [{ec90[0]:+.3f},{ec90[1]:+.3f}; "
            f"{ec95[0]:+.3f},{ec95[1]:+.3f}]"
        )

    output = "\n".join(lines) + "\n"
    with open(args.out, "w") as f:
        f.write(output)
    print(output, end="")


if __name__ == "__main__":
    main()
