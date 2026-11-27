#!/usr/bin/env python3
"""C2MR ranking headroom with African correctness held fixed.

Per model, the African answers and correctness labels stay the same; only the ranking score
changes: observed African confidence, English confidence on the same item and rotation, a fixed
random score, or the oracle (correct first, an upper bound). English full-coverage error sets
the risk budget.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict

import numpy as np

from africal.languages import TIER
from africal.metrics import coverage_to_match_risk


def load(path):
    """rows[model][lang][id][rotation] = (confidence, correctness)."""
    rows = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    with open(path) as f:
        for r in csv.DictReader(f):
            lang = r["lang"]
            if lang != "eng" and TIER.get(lang, -1) not in (0, 1, 2):
                continue
            rows[r["model"]][lang][int(r["id"])][int(r["rotation"])] = (float(r["conf"]), int(r["correct"]))
    return rows


def fixed_random_scores(rows, seed):
    rng = np.random.default_rng(seed)
    scores = {}
    for model in sorted(rows):
        for lang in sorted(rows[model]):
            if lang == "eng":
                continue
            for i in sorted(rows[model][lang]):
                for rotation in sorted(rows[model][lang][i]):
                    scores[(model, lang, i, rotation)] = float(rng.random())
    return scores


def model_variants(rows, model, selected_ids, random_scores):
    """Return languages-pooled C2MR for four rankings on one clustered id draw."""
    eng_conf, eng_y = [], []
    for i in selected_ids:
        for rotation in sorted(rows[model]["eng"].get(i, {})):
            confidence, correct = rows[model]["eng"][i][rotation]
            eng_conf.append(confidence)
            eng_y.append(correct)
    if not eng_y:
        return None
    budget = 1.0 - float(np.mean(eng_y))

    actual, transferred, random, oracle, correct = [], [], [], [], []
    african_languages = [lang for lang in sorted(rows[model]) if lang != "eng"]
    language_index = {lang: index for index, lang in enumerate(african_languages)}
    for lang in african_languages:
        for i in selected_ids:
            english_rotations = rows[model]["eng"].get(i, {})
            for rotation in sorted(rows[model][lang].get(i, {})):
                if rotation not in english_rotations:
                    continue
                afr_conf, afr_correct = rows[model][lang][i][rotation]
                eng_score, _ = english_rotations[rotation]
                actual.append(afr_conf)
                transferred.append(eng_score)
                random.append(random_scores[(model, lang, i, rotation)])
                # Correct rows rank above every incorrect row. The deterministic fractional
                # term lets the oracle spend the allowed risk one incorrect row at a time,
                # while repeated copies of one bootstrapped cluster remain tied.
                tie_breaker = (
                    language_index[lang] * 1_000_000 + int(i) * 10 + int(rotation)
                ) / 100_000_000.0
                oracle.append(2.0 * float(afr_correct) + tie_breaker)
                correct.append(afr_correct)
    if not correct:
        return None

    y = np.asarray(correct, dtype=float)
    return {
        "actual": coverage_to_match_risk(np.asarray(actual), y, budget),
        "english-transfer": coverage_to_match_risk(np.asarray(transferred), y, budget),
        "random": coverage_to_match_risk(np.asarray(random), y, budget),
        "oracle": coverage_to_match_risk(np.asarray(oracle), y, budget),
        "african_accuracy": float(y.mean()),
        "risk_budget": budget,
        "n_african": int(y.size),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--task", default="")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = load(args.csv)
    models = sorted(rows)
    shared = None
    for model in models:
        model_ids = set(rows[model]["eng"])
        shared = model_ids if shared is None else shared & model_ids
    ids = np.asarray(sorted(shared), dtype=int)
    random_scores = fixed_random_scores(rows, args.seed + 17)
    variants = ["actual", "english-transfer", "random", "oracle"]

    point_by_model = {}
    for model in models:
        point_by_model[model] = model_variants(rows, model, list(ids), random_scores)
    point = {
        variant: float(np.mean([point_by_model[model][variant] for model in models]))
        for variant in variants
    }

    samples = {variant: [] for variant in variants}
    rng = np.random.default_rng(args.seed)
    for _ in range(args.n_boot):
        draw = list(ids[rng.integers(0, len(ids), len(ids))])
        replicate = {variant: [] for variant in variants}
        for model in models:
            result = model_variants(rows, model, draw, random_scores)
            if result is None:
                continue
            for variant in variants:
                replicate[variant].append(result[variant])
        for variant in variants:
            if replicate[variant]:
                samples[variant].append(float(np.mean(replicate[variant])))

    lines = [
        "# C2MR fixed-accuracy ranking-headroom sensitivity",
        f"task={args.task or args.csv}",
        f"models ({len(models)}): {models}",
        f"shared English question ids={len(ids)}; B={args.n_boot}; seed={args.seed}",
        "",
        "## Per-model point estimates",
    ]
    for model in models:
        result = point_by_model[model]
        lines.append(
            f"  {model[:26]:26} acc={result['african_accuracy']:.3f} "
            f"budget={result['risk_budget']:.3f} n={result['n_african']} "
            + " ".join(f"{variant}={result[variant]:.3f}" for variant in variants)
        )
    lines.extend(["", "## Mean across models with shared-id bootstrap"])
    for variant in variants:
        values = np.asarray(samples[variant], dtype=float)
        lo90, hi90 = np.quantile(values, [0.05, 0.95])
        lo95, hi95 = np.quantile(values, [0.025, 0.975])
        lines.append(
            f"  {variant:16} {point[variant]:.3f}; 90% [{lo90:.3f},{hi90:.3f}]; "
            f"95% [{lo95:.3f},{hi95:.3f}]"
        )
    lines.append(
        f"  observed-to-oracle headroom={point['oracle'] - point['actual']:.3f}; "
        f"English-transfer gain={point['english-transfer'] - point['actual']:+.3f}"
    )

    output = "\n".join(lines) + "\n"
    with open(args.out, "w") as f:
        f.write(output)
    print(output, end="")


if __name__ == "__main__":
    main()
