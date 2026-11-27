#!/usr/bin/env python3
"""Translate-test: AUROC on machine-translated African items vs selected-hard English.

Each African AfriMMLU item is translated to English (NLLB-200-distilled-600M) and answered by
the same model. Per model, delta = AUROC(translate-test pool) - AUROC(English degraded to the
translate-test accuracy). The pooled delta is reported with id-clustered 90% and 95% CIs; each
replicate uses one id draw shared by all models.

    python -m scripts.translate_test --n-boot 10000 --out results/analysis/translate_test.txt
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np

from africal.metrics import auroc, expected_calibration_error
from scripts import matched_accuracy_bootstrap as matched
from scripts.matched_accuracy_bootstrap import pool


def load_eng(paths):
    """eng[model][id] = list of (conf, correct), English rows only, merged over paths."""
    eng = defaultdict(lambda: defaultdict(list))
    seen = {}
    for path in paths:
        with open(path) as f:
            for r in csv.DictReader(f):
                if r["lang"] != "eng":
                    continue
                model, item_id = r["model"], int(r["id"])
                key = (model, item_id, int(r["rotation"]))
                record = (float(r["conf"]), int(r["correct"]))
                if key in seen:
                    if seen[key] != record:
                        raise ValueError(f"Conflicting duplicate English row for {key}")
                    continue
                seen[key] = record
                eng[model][item_id].append(record)
    return eng


def load_tt(path):
    """tt[model][id] = list of (conf, correct), pooling all MT African languages per id."""
    tt = defaultdict(lambda: defaultdict(list))
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["lang"] == "eng":
                continue
            tt[r["model"]][int(r["id"])].append((float(r["conf"]), int(r["correct"])))
    return tt


def crossfit_difficulty(eng, model):
    """d[id] = mean English correctness of all OTHER models on that id (lower = harder)."""
    diff = defaultdict(list)
    for m2 in eng:
        if m2 == model:
            continue
        for i, recs in eng[m2].items():
            diff[i].extend(c for _, c in recs)
    return {i: float(np.mean(v)) for i, v in diff.items()}


def ece(conf, correct):
    return expected_calibration_error(
        np.asarray(conf, dtype=float), np.asarray(correct, dtype=float), adaptive=True
    )


def delta_cell(eng_by_id, tt_by_id, sel_ids, difficulty, selection_mode="adaptive",
               fold_map=None, n_folds=5):
    """AUROC_tt - AUROC_match on one id draw. Returns dict or None if degenerate."""
    tc, ty = pool(tt_by_id, sel_ids)
    if ty.size == 0 or ty.min() == ty.max():
        return None
    a_star = float(ty.mean())
    selection = matched.select_english(eng_by_id, tt_by_id, sel_ids, difficulty, a_star,
                                       selection_mode, fold_map, n_folds)
    if selection is None:
        return None
    ec, ey, _ = selection
    if ey.size == 0 or ey.min() == ey.max():
        return None
    au_tt, au_match = auroc(tc, ty), auroc(ec, ey)
    ece_tt, ece_match = ece(tc, ty), ece(ec, ey)
    return {"acc_tt": a_star, "eng_deg_acc": float(ey.mean()), "n_tt": int(ty.size),
            "n_eng": int(ey.size), "au_tt": au_tt, "au_match": au_match,
            "delta": au_tt - au_match, "ece_tt": ece_tt, "ece_match": ece_match,
            "delta_ece": ece_tt - ece_match}


def common_ids(eng, tt, models):
    """Question ids with both English and translate-test rows for every model."""
    shared = None
    for model in models:
        model_ids = set(eng[model]) & set(tt[model])
        shared = model_ids if shared is None else shared & model_ids
    return np.asarray(sorted(shared or ()), dtype=int)


def pooled_bootstrap(eng, tt, models, difficulties, n_boot, rng,
                     selection_mode="adaptive", n_folds=5, fold_seed=0):
    """Bootstrap the mean model delta using one common id draw per replicate.

    Returns (boot_delta, boot_delta_ece, common_ids).
    """
    ids = common_ids(eng, tt, models)
    if ids.size == 0:
        return np.asarray([], dtype=float), np.asarray([], dtype=float), ids

    boot, boot_ece = [], []
    n = len(ids)
    fold_map = matched.make_fold_map(ids, n_folds=n_folds, seed=fold_seed)
    for _ in range(n_boot):
        draw = list(ids[rng.integers(0, n, n)])
        deltas, deltas_ece = [], []
        for model in models:
            result = delta_cell(eng[model], tt[model], draw, difficulties[model],
                                selection_mode, fold_map, n_folds)
            if result is not None:
                deltas.append(result["delta"])
                deltas_ece.append(result["delta_ece"])
        if deltas:
            boot.append(float(np.mean(deltas)))
            boot_ece.append(float(np.mean(deltas_ece)))
    return np.asarray(boot, dtype=float), np.asarray(boot_ece, dtype=float), ids


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tt", default="results/analysis/items_tt_afrimmlu.csv")
    ap.add_argument("--eng", default="results/analysis/items_cap7_afrimmlu_tp.csv,"
                                     "results/analysis/items_lad10_afrimmlu_tp.csv")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/analysis/translate_test.txt")
    ap.add_argument("--selection-mode", choices=["adaptive", "outer-crossfit"],
                    default="adaptive")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--fold-seed", type=int, default=0)
    args = ap.parse_args()

    eng = load_eng(args.eng.split(","))
    tt = load_tt(args.tt)
    models = sorted(set(tt) & set(eng))
    if not models:
        sys.exit("No models with both translate-test and English pools.")
    rng = np.random.default_rng(args.seed)

    L = []
    L.append("=" * 78)
    L.append("Translate-test: AUROC_tt vs selected-hard English AUROC_match(acc_tt)")
    L.append(f"id-clustered bootstrap n_boot={args.n_boot}; margin +/-0.03")
    L.append(f"English-tail selection={args.selection_mode}; outer folds={args.n_folds}, "
             f"fold seed={args.fold_seed}")
    L.append("delta = AUROC_tt - AUROC_match")
    L.append("=" * 78)
    L.append("")
    L.append(f"models (n={len(models)}): {models}")
    L.append("")

    L.append("## Per-model point estimates")
    diffs = {m: crossfit_difficulty(eng, m) for m in models}
    per_model_point = {}
    for m in models:
        ids = sorted(set(eng[m]) & set(tt[m]))
        fold_map = matched.make_fold_map(ids, n_folds=args.n_folds, seed=args.fold_seed)
        pt = delta_cell(eng[m], tt[m], ids, diffs[m], args.selection_mode,
                        fold_map, args.n_folds)
        per_model_point[m] = pt
        if pt is None:
            L.append(f"  {m[:24]:24}  (degenerate -- skipped)")
            continue
        L.append(f"  {m[:24]:24}  acc_tt={pt['acc_tt']:.3f}  engDeg={pt['eng_deg_acc']:.3f}  "
                 f"AUROC_tt={pt['au_tt']:.3f}  AUROC_match={pt['au_match']:.3f}  "
                 f"delta={pt['delta']:+.3f}  dECE={pt['delta_ece']:+.3f}")
    L.append("")

    valid = [m for m in models if per_model_point[m] is not None]
    shared_ids = common_ids(eng, tt, valid)
    shared_fold_map = matched.make_fold_map(
        shared_ids, n_folds=args.n_folds, seed=args.fold_seed
    )
    shared_points = [
        delta_cell(eng[m], tt[m], list(shared_ids), diffs[m], args.selection_mode,
                   shared_fold_map, args.n_folds)
        for m in valid
    ]
    point_pooled = float(np.mean([r["delta"] for r in shared_points if r is not None]))
    point_ece = float(np.mean([r["delta_ece"] for r in shared_points if r is not None]))

    boot, boot_ece, shared_ids = pooled_bootstrap(
        eng, tt, valid, diffs, args.n_boot, rng, args.selection_mode,
        args.n_folds, args.fold_seed
    )
    if boot.size == 0:
        raise RuntimeError("No valid shared-id bootstrap replicates")
    lo90, hi90 = (float(np.quantile(boot, 0.05)), float(np.quantile(boot, 0.95)))
    lo95, hi95 = (float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975)))
    ece_lo90, ece_hi90 = (float(np.quantile(boot_ece, 0.05)),
                          float(np.quantile(boot_ece, 0.95)))
    ece_lo95, ece_hi95 = (float(np.quantile(boot_ece, 0.025)),
                          float(np.quantile(boot_ece, 0.975)))

    L.append("## Pooled across models (shared id draw per replicate)")
    L.append(f"  pooled delta = {point_pooled:+.3f}   90% CI [{lo90:+.3f}, {hi90:+.3f}]   "
             f"95% CI [{lo95:+.3f}, {hi95:+.3f}]")
    L.append(f"  pooled dECE = {point_ece:+.3f}   90% CI [{ece_lo90:+.3f}, {ece_hi90:+.3f}]   "
             f"95% CI [{ece_lo95:+.3f}, {ece_hi95:+.3f}]")
    L.append(f"  shared question ids: {len(shared_ids)}; n_boot valid: {len(boot)}/{args.n_boot}")
    L.append(f"  bootstrap fraction delta > 0: {np.mean(boot > 0):.3f}; "
             f"delta > +0.03: {np.mean(boot > 0.03):.3f}")

    out = "\n".join(L) + "\n"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write(out)
    print(out, end="")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
