#!/usr/bin/env python3
"""Count the AfriMMLU questions whose removal erases the equal-difficulty AUROC gap.

design_stress_tests.py counts the removals that make the hard-tail contrast non-positive
and the reweighted contrast positive. Here the statistic is the covariate-adjusted AUROC
contrast (equal weight per difficulty decile), averaged over the models. Questions are
removed greedily: at each step, recompute every remaining question's influence and drop the
one whose removal raises the contrast most. Decile boundaries stay those of the full
question set.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts import reference_set_sensitivity as rss

MODELS = ("Llama-3.1-8B-Instruct,Qwen2.5-32B-Instruct-AWQ,Qwen2.5-7B-Instruct,"
          "Qwen3-32B-AWQ,Qwen3-8B,aya-expanse-8b,gemma-2-9b-it")


def adjusted_gap(dataset, keep):
    w = keep.astype(float)
    return float(np.mean([
        rss.covariate_adjusted_auroc(obj["eng"], obj["afr"], obj["deciles"], w)["dAUROC_eqw"]
        for obj in (dataset["per_model"][m] for m in dataset["models"])]))


def _decile_aurocs(obj, w, k):
    wk = w * (obj["deciles"] == k)
    return obj["afr"].stats(wk)["auroc"], obj["eng"].stats(wk)["auroc"]


def _model_gap(afr, eng):
    both = np.isfinite(afr) & np.isfinite(eng)
    return float((afr[both] - eng[both]).mean())


def removals_to_erase(dataset, max_steps):
    """Greedy removals until the (negative) contrast reaches zero. Returns (k or None, path).

    Removing a question changes only its own decile, so each candidate needs one decile
    recomputed per model rather than the whole contrast.
    """
    objs = [dataset["per_model"][m] for m in dataset["models"]]
    keep = np.ones(len(dataset["ids"]), bool)
    cache = [np.array([_decile_aurocs(obj, keep.astype(float), k) for k in range(rss.N_DECILES)])
             for obj in objs]
    path = []
    for step in range(max_steps):
        best, best_j = -np.inf, None
        for j in np.flatnonzero(keep):
            keep[j] = False
            w = keep.astype(float)
            gaps = []
            for obj, c in zip(objs, cache):
                k = obj["deciles"][j]
                afr, eng = c[:, 0].copy(), c[:, 1].copy()
                afr[k], eng[k] = _decile_aurocs(obj, w, k)
                gaps.append(_model_gap(afr, eng))
            keep[j] = True
            theta = float(np.mean(gaps))
            if theta > best:
                best, best_j = theta, j
        keep[best_j] = False
        w = keep.astype(float)
        for obj, c in zip(objs, cache):
            k = obj["deciles"][best_j]
            c[k] = _decile_aurocs(obj, w, k)
        path.append((int(dataset["ids"][best_j]), best))
        if best >= 0:
            return step + 1, path
    return None, path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", default=MODELS)
    ap.add_argument("--difficulty-csv", default="results/analysis/metabench/difficulty_metabench_all.csv",
                    help="external difficulty; pass 'own' for the cross-fitted Rasch difficulty")
    ap.add_argument("--max-steps", type=int, default=240)
    ap.add_argument("--out", default="results/analysis/adjusted_gap_removals")
    args = ap.parse_args()

    cfg = {"task": "afrimmlu_tp", **rss.TASKS["afrimmlu_tp"], "models": args.models}
    if args.difficulty_csv != "own":
        cfg["difficulty"] = rss.load_difficulty_csv(args.difficulty_csv)
    dataset = rss.load_dataset(**cfg)
    keep = np.ones(len(dataset["ids"]), bool)
    base = adjusted_gap(dataset, keep)
    k, path = removals_to_erase(dataset, args.max_steps)

    source = "own" if args.difficulty_csv == "own" else Path(args.difficulty_csv).stem
    result = {"models": dataset["models"], "difficulty": source, "n_ids": len(dataset["ids"]),
              "estimate": base, "removals_to_erase": k, "max_steps": args.max_steps,
              "path": [{"id": i, "estimate_after": t} for i, t in path]}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{source}.json").write_text(json.dumps(result, indent=1))
    shown = k if k is not None else f"more than {args.max_steps}"
    print(f"{source}: estimate {base:+.3f} over {len(dataset['ids'])} questions; "
          f"removals to reach zero: {shown}; after {len(path)} removals {path[-1][1]:+.3f}")


if __name__ == "__main__":
    main()
