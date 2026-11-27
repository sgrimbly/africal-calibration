#!/usr/bin/env python3
"""Pipeline check: run a model on English MMLU (0-shot) and compare its accuracy with the
provider-reported number.

Uses the same vLLM, chat-template, rotation and bootstrap code as the main sweep, so a
broken pipeline (low accuracy or a low parse rate) shows up here first. The tolerance is
wide because most reported numbers are 5-shot.

    python -m scripts.mmlu_sanity_check --model Qwen/Qwen3-8B --limit 1000 --n-rotations 4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from africal.metrics import bootstrap_ci, expected_calibration_error
from africal.run_vllm import run as run_vllm

# Approximate English MMLU accuracies, as reported by the source in the protocol column. Most
# are 5-shot while this check is 0-shot, so the floor sits a wide tolerance below each.
REFERENCE = {
    # model_id: (reported_accuracy, source_protocol, tolerance_pp_below)
    "CohereLabs/aya-expanse-8b":     (0.554, "Global-MMLU 0-shot, chat template",            8.0),
    "meta-llama/Meta-Llama-3-8B":    (0.666, "MMLU 5-shot raw completion (Meta)",           10.0),
    "meta-llama/Llama-3.3-70B-Instruct": (0.860, "MMLU 0-shot (Meta)",                       6.0),
    "Qwen/Qwen3-8B":                 (0.720, "MMLU 0-shot chat template (Qwen)",             8.0),
    "google/gemma-3-27b-it":         (0.780, "MMLU 5-shot (Google)",                        10.0),
    "lelapa/InkubaLM-0.4B":          (0.250, "near-random; not designed for MMLU",          15.0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=500, help="number of MMLU items")
    ap.add_argument("--n-rotations", type=int, default=4)
    ap.add_argument("--arm", default="token_prob",
                    choices=["token_prob", "verbalised", "self_consistency"])
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--out", default=None,
                    help="default: results/<model>-mmlu_en-all-<arm>-en.jsonl")
    args = ap.parse_args()

    out_path = args.out or f"results/{Path(args.model).name}-mmlu_en-all-{args.arm}-en.jsonl"

    run_vllm(
        model=args.model,
        task="mmlu_en",
        lang="all",
        arm=args.arm,
        instruction_language="en",
        n_samples=10,
        dtype=args.dtype,
        gpus=args.gpus,
        limit=args.limit,
        out_path=out_path,
        n_rotations=args.n_rotations,
    )

    rows = [json.loads(line) for line in open(out_path)]
    parsed = [r for r in rows if r["pred"] is not None]
    if not parsed:
        print("FAIL: no items parsed", file=sys.stderr)
        return 2
    # rotation-aware: average correctness per item, then bootstrap over items
    by_item: dict[int, list[tuple[float, int]]] = {}
    for r in parsed:
        by_item.setdefault(r["id"], []).append((r["confidence"], r["correct"]))
    confs = np.array([np.mean([c for c, _ in v]) for v in by_item.values()])
    corrs = np.array([np.mean([k for _, k in v]) for v in by_item.values()])

    n_items = len(by_item)
    parse_rate = len(parsed) / len(rows)
    acc_pt, acc_lo, acc_hi = bootstrap_ci(lambda c, k: float(k.mean()), confs, corrs)
    ece_pt, ece_lo, ece_hi = bootstrap_ci(expected_calibration_error, confs, corrs)

    ref = REFERENCE.get(args.model)
    print(f"\n=== English MMLU check: {args.model} ===")
    print(f"items={n_items}  rotations={args.n_rotations}  parse_rate={parse_rate:.3f}")
    print(f"accuracy = {acc_pt:.3f}  [{acc_lo:.3f}, {acc_hi:.3f}]   (bootstrap 95% CI)")
    print(f"mean_conf= {confs.mean():.3f}")
    print(f"ECE      = {ece_pt:.3f}  [{ece_lo:.3f}, {ece_hi:.3f}]")

    if ref is None:
        print("STATUS: no reference accuracy for this model in REFERENCE", file=sys.stderr)
        return 0
    expected, protocol, tol = ref
    floor = expected - tol / 100.0
    print(f"expected = {expected:.3f}   ({protocol})")
    print(f"floor    = {floor:.3f}   (= expected - {tol:.0f} pp)")
    if acc_pt >= floor:
        print("STATUS: PASS (accuracy >= floor)")
        return 0
    print("STATUS: FAIL (accuracy < floor)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
