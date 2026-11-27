#!/usr/bin/env python3
"""Subject-standardised hard-tail comparisons and exact-paired support audits.

Bootstrap draws resample question IDs (within subject for AfriMMLU), keeping every
rotation and language copy and sharing the draw across models; hard-tail selection is
re-fitted in every replicate. Subject weights are fixed at the common-ID benchmark
shares, so a weighted mean of subject AUROCs is not a pooled AUROC.

    python -m scripts.response_subject_support --n-boot 2000
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from scripts import matched_accuracy_bootstrap as matched

METRICS = ("accuracy", "auroc", "ece")
MIN_ENGLISH_ROWS = 100  # selection needs more than this many English rows
WEAK_GAP = .02          # |controlled accuracy gap| above this is flagged as a weak match
FEW_IDS = 26            # 26 IDs x 4 English rotations is the smallest support above 100 rows


class WeightedPool:
    """Confidence-sorted rows of one pool; integer ID weights reproduce repeated rows."""

    def __init__(self, by_id, ids):
        records = [(c, y, j) for j, i in enumerate(ids) for c, y in by_id[int(i)]]
        a = np.asarray(records, float)
        order = np.argsort(a[:, 0], kind="stable")
        self.c, self.y = a[order, 0], a[order, 1]
        self.id_index = a[order, 2].astype(int)
        self.starts = np.r_[0, np.flatnonzero(np.diff(self.c)) + 1]
        self.id_n = np.bincount(self.id_index, minlength=len(ids))
        self.id_y = np.bincount(self.id_index, weights=self.y, minlength=len(ids))

    def stats(self, weights):
        w = np.asarray(weights)[self.id_index]
        n = int(w.sum())
        if not n:
            return {k: float("nan") for k in METRICS}
        wp = w * self.y
        npos = wp.sum()
        nneg = n - npos
        pos = np.add.reduceat(wp, self.starts)
        neg = np.add.reduceat(w - wp, self.starts)
        auc = (np.dot(pos, np.cumsum(neg) - 0.5 * neg) / (npos * nneg)
               if npos > 0 and nneg > 0 else float("nan"))
        # numpy quantile(method='linear') on the integer-expanded confidence rows.
        cumulative = np.cumsum(w)
        ranks = np.linspace(0, n - 1, 16)
        lower, upper = np.floor(ranks).astype(int), np.ceil(ranks).astype(int)
        clo = self.c[np.searchsorted(cumulative, lower, side="right")]
        chi = self.c[np.searchsorted(cumulative, upper, side="right")]
        edges = clo + (chi - clo) * (ranks - lower)
        edges[0], edges[-1] = 0.0, 1.0
        edges = np.unique(edges)
        boundaries = np.r_[0, np.searchsorted(self.c, edges[1:-1], side="left"), len(w)]
        cumulative_residual = np.r_[0.0, np.cumsum(w * (self.y - self.c))]
        ece = np.abs(np.diff(cumulative_residual[boundaries])).sum() / n
        return {"accuracy": float(npos / n), "auroc": float(auc), "ece": float(ece)}


class Selection:
    def __init__(self, eng, afr, scores, fold_map, min_rows=100):
        self.eng, self.afr = eng, afr
        self.scores = np.asarray(scores, float)
        self.folds = np.asarray(fold_map, int)
        self.min_rows = min_rows
        self.score_levels, self.score_group = np.unique(self.scores, return_inverse=True)

    def target(self, w):
        n = np.dot(w, self.afr.id_n)
        return float(np.dot(w, self.afr.id_y) / n) if n else float("nan")

    def adaptive(self, draw):
        """First crossing of the African target, keeping draw order within score ties."""
        draw = np.asarray(draw, int)
        weights = np.bincount(draw, minlength=len(self.scores))
        target = self.target(weights)
        order = draw[np.argsort(self.scores[draw], kind="stable")]
        ns = np.cumsum(self.eng.id_n[order])
        acc = np.cumsum(self.eng.id_y[order]) / ns
        candidates = ns > self.min_rows
        crossing = np.flatnonzero(candidates & (acc >= target))
        end = int(crossing[0] + 1) if crossing.size else len(order)
        selected = np.bincount(order[:end], minlength=len(self.scores))
        feasible = acc[candidates]
        diagnostic = {
            "fit_failed_folds": int(not feasible.size),
            "train_target_outside_range": int(not feasible.size or target < feasible.min()
                                              or target > feasible.max()),
            "train_min_possible_gap": (float(np.min(np.abs(feasible-target))) if feasible.size
                                       else float("nan")),
        }
        return selected, diagnostic

    def fit_cutoff(self, weights):
        """Use only training weights; retain complete donor-score tie groups."""
        target = self.target(weights)
        n = np.cumsum(np.bincount(self.score_group, weights=weights*self.eng.id_n,
                                 minlength=len(self.score_levels)))
        y = np.cumsum(np.bincount(self.score_group, weights=weights*self.eng.id_y,
                                 minlength=len(self.score_levels)))
        candidates = np.flatnonzero(n > self.min_rows)
        if not candidates.size or not np.isfinite(target):
            return None
        acc = y[candidates] / n[candidates]
        # Empty-score groups may repeat a candidate; the first/harder wins ties.
        index = int(np.argmin(np.abs(acc-target)))
        return {"cutoff": float(self.score_levels[candidates[index]]), "target": target,
                "train_eng_accuracy": float(acc[index]),
                "target_outside_range": int(target < acc.min() or target > acc.max()),
                "minimum_gap": float(abs(acc[index]-target))}

    def outer(self, draw, return_folds=False):
        weights = np.bincount(np.asarray(draw, int), minlength=len(self.scores))
        selected = np.zeros_like(weights)
        diagnostics = []
        failed = 0
        for fold in sorted(set(self.folds)):
            heldout = self.folds == fold
            if not np.any(weights[heldout]):
                continue
            fitted = self.fit_cutoff(weights * (~heldout))
            if fitted is None:
                failed += 1
                continue
            take = heldout & (self.scores <= fitted["cutoff"])
            selected[take] = weights[take]
            if not np.any(selected[heldout]):
                failed += 1
            n_heldout = int(np.count_nonzero(selected[heldout]))
            diagnostics.append({"fold": int(fold), **fitted,
                                "heldout_selected_distinct_ids": n_heldout})
        min_gap = (float(np.mean([d["minimum_gap"] for d in diagnostics])) if diagnostics
                   else float("nan"))
        info = {"fit_failed_folds": failed,
                "train_target_outside_range": sum(d["target_outside_range"] for d in diagnostics),
                "train_min_possible_gap": min_gap}
        if return_folds:
            info["folds"] = diagnostics
        # As in matched.outer_crossfit_selection, any failed fold makes the selection undefined.
        return (None if failed else selected), info


def four_way(eng, afr, full_weights, selected_weights):
    """Metrics of the four pools (full/selected English and African) and their differences."""
    out = {}
    pools = {"Efull": eng.stats(full_weights), "Afull": afr.stats(full_weights),
             "Eselected": eng.stats(selected_weights), "Aselected": afr.stats(selected_weights)}
    for pool, values in pools.items():
        out.update({f"{pool}_{metric}": value for metric, value in values.items()})
    for metric in METRICS:
        ef, af, es, ass = [pools[k][metric] for k in ("Efull", "Afull", "Eselected", "Aselected")]
        out.update({f"raw_{metric}": af-ef,
                    f"controlled_{metric}": af-es,
                    f"paired_{metric}": ass-es,
                    f"African_selection_{metric}": af-ass,
                    f"English_selection_{metric}": es-ef})
    out.update({"n_full_distinct_ids": int(np.count_nonzero(full_weights)),
                "n_selected_distinct_ids": int(np.count_nonzero(selected_weights)),
                "n_selected_draws": int(np.sum(selected_weights)),
                "n_selected_english_rows": int(np.dot(selected_weights, eng.id_n)),
                "weak_match": float(abs(out["controlled_accuracy"]) > WEAK_GAP),
                "few_selected_ids": float(np.count_nonzero(selected_weights) < FEW_IDS)})
    return out


def fixed_weight_summary(rows, weights):
    """Weighted sum of every field across rows; a NaN in any row propagates."""
    keys = rows[0].keys()
    return {k: float(np.sum([weights[j] * rows[j][k] for j in range(len(rows))])) for k in keys}


def stratified_draw(groups, rng):
    return {name: rng.choice(indices, len(indices), replace=True)
            for name, indices in groups.items()}


def load_dataset(path, subject_path, task, fold_seed=0, min_rows=MIN_ENGLISH_ROWS):
    rows = matched.load(path)
    models = sorted(rows)
    shared = sorted(set.intersection(*(set(rows[m]["eng"]) & set(rows[m]["afr"])
                                       for m in models)))
    if not shared:
        raise ValueError("No common question IDs")
    if subject_path:
        with open(subject_path) as f:
            subjects = {int(r["id"]): r["subject"] for r in csv.DictReader(f)}
        if set(shared) - subjects.keys():
            raise ValueError("Missing subject labels")
        names = sorted({subjects[i] for i in shared})
        groups = {s: np.array([j for j, i in enumerate(shared) if subjects[i] == s])
                  for s in names}
    else:
        groups = {"all": np.arange(len(shared))}
    group_weights = {s: len(js) / len(shared) for s, js in groups.items()}
    global_folds = matched.make_fold_map(shared, seed=fold_seed)
    objects = {}
    for m in models:
        donor = matched.crossfit_difficulty(rows, m)
        objects[m] = {}
        scopes = {"global": np.arange(len(shared)), **(groups if subject_path else {})}
        for scope, indices in scopes.items():
            ids = [shared[j] for j in indices]
            eng, afr = WeightedPool(rows[m]["eng"], ids), WeightedPool(rows[m]["afr"], ids)
            fmap = global_folds if scope == "global" else matched.make_fold_map(ids, seed=fold_seed)
            selector = Selection(eng, afr, [donor[i] for i in ids], [fmap[i] for i in ids],
                                 min_rows)
            objects[m][scope] = {"ids": ids, "indices": indices, "eng": eng, "afr": afr,
                                 "selector": selector}
    return {"task": task, "models": models, "ids": shared, "groups": groups,
            "group_weights": group_weights, "subjects": bool(subject_path), "objects": objects}


def evaluate(dataset, seed=None, point=False):
    rng = np.random.default_rng(seed)
    if point:
        draws = {s: x.copy() for s, x in dataset["groups"].items()}
    else:
        draws = stratified_draw(dataset["groups"], rng)
    # The point estimate keeps the original ID order. Bootstrap draws shuffle the concatenated
    # strata so that, within donor-score ties, the first crossing does not favour the
    # alphabetically first subject; counts stay subject-stratified.
    if point:
        global_draw = np.arange(len(dataset["ids"]))
    else:
        global_draw = rng.permutation(np.concatenate(list(draws.values())))
    result = {}
    details = []
    for model in dataset["models"]:
        for scope, obj in dataset["objects"][model].items():
            if scope == "global":
                draw = global_draw
            else:
                draw = np.searchsorted(obj["indices"], draws[scope])
            full_weights = np.bincount(draw, minlength=len(obj["ids"]))
            for mode in ("adaptive", "outer-crossfit"):
                selected, diagnostics = (obj["selector"].adaptive(draw) if mode == "adaptive"
                                          else obj["selector"].outer(draw, return_folds=point))
                numeric_diag = {k: v for k, v in diagnostics.items() if k != "folds"}
                values = four_way(obj["eng"], obj["afr"], full_weights,
                                  np.zeros_like(full_weights) if selected is None else selected)
                if selected is None:
                    for k in list(values):
                        if not k.startswith(("Efull_", "Afull_", "raw_", "n_full_")):
                            values[k] = float("nan")
                values.update(numeric_diag)
                if scope == "global" and dataset["subjects"]:
                    for subject, indices in dataset["groups"].items():
                        share = (float(np.sum(selected[indices]) / selected.sum())
                                 if selected is not None and selected.sum() else float("nan"))
                        values[f"selected_share_{subject}"] = share
                key = f"{model}|{scope}|{mode}"
                result[key] = values
                if point:
                    selected_ids = ([obj["ids"][j] for j in np.flatnonzero(selected)]
                                    if selected is not None else [])
                    details.append({"model": model, "scope": scope, "mode": mode,
                                    "selected_ids": selected_ids, "diagnostics": diagnostics})
        if dataset["subjects"]:
            for mode in ("adaptive", "outer-crossfit"):
                weights = list(dataset["group_weights"].values())
                records = [result[f"{model}|{s}|{mode}"] for s in dataset["groups"]]
                standardised = fixed_weight_summary(records, weights)
                # Support size is a union across disjoint subjects, not a weighted metric.
                for field in ("n_full_distinct_ids", "n_selected_distinct_ids",
                              "n_selected_draws", "n_selected_english_rows"):
                    standardised[field] = float(np.sum([record[field] for record in records]))
                result[f"{model}|subject_standardised|{mode}"] = standardised
    scopes = ["global"]
    if dataset["subjects"]:
        scopes += list(dataset["groups"]) + ["subject_standardised"]
    for scope in scopes:
        for mode in ("adaptive", "outer-crossfit"):
            records = [result[f"{model}|{scope}|{mode}"] for model in dataset["models"]]
            result[f"ALL_MODELS|{scope}|{mode}"] = fixed_weight_summary(
                records, [1/len(records)]*len(records))
    return result, details


_WORK_DATASETS = None


def init_worker(configs):
    global _WORK_DATASETS
    _WORK_DATASETS = [load_dataset(**c) for c in configs]


def run_replicate(seed):
    return [evaluate(d, seed=seed)[0] for d in _WORK_DATASETS]


def save_results(dataset, point, details, boot, output, metadata):
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, values in point.items():
        model, scope, mode = key.split("|")
        for metric, estimate in values.items():
            samples = np.asarray([b[key][metric] for b in boot])
            valid = samples[np.isfinite(samples)]
            interval = np.quantile(valid, [.025, .975]) if len(valid) else [np.nan, np.nan]
            rows.append({"task": dataset["task"], "model": model, "scope": scope, "mode": mode,
                         "metric": metric, "point": estimate,
                         "lo95": interval[0], "hi95": interval[1],
                         "bootstrap_valid": len(valid), "bootstrap_requested": len(boot)})
    with (output / "estimates.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "selection_details.json").write_text(json.dumps(details, indent=2))
    keys = [(k, v) for k in point for v in point[k]]
    matrix = np.array([[b[k][v] for k, v in keys] for b in boot])
    np.savez_compressed(output / "bootstrap.npz", values=matrix,
                        columns=np.array([f"{k}|{v}" for k, v in keys]))
    provenance = {**metadata, "task": dataset["task"], "models": dataset["models"],
                  "common_ids": dataset["ids"], "fixed_subject_weights": dataset["group_weights"]}
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2))
    index = {(r["model"], r["scope"], r["mode"], r["metric"]): r for r in rows}

    def fmt(scope, mode, metric, model="ALL_MODELS"):
        r = index[(model, scope, mode, metric)]
        if metric.startswith("n_"):
            return f'{r["point"]:.1f}'
        conditional = " conditional" if r["bootstrap_valid"] < r["bootstrap_requested"] else ""
        return (f'{r["point"]:.4f} [{r["lo95"]:.4f}, {r["hi95"]:.4f}] '
                f'({r["bootstrap_valid"]}/{r["bootstrap_requested"]}{conditional})')

    def row(cells):
        return "|" + "|".join(cells) + "|"

    modes = ("adaptive", "outer-crossfit")
    lines = [
        f"# {dataset['task']}: subject and support response audit", "",
        f"{len(dataset['models'])} models; {len(dataset['ids'])} common IDs; B={len(boot)}; "
        f"seed={metadata['seed']}.",
        "Differences are African minus English over four pools, full English (Efull), full "
        "African (Afull), selected English (Eselected) and African on the selected IDs "
        "(Aselected): controlled=Afull−Eselected, paired=Aselected−Eselected, "
        "African_selection=Afull−Aselected, English_selection=Eselected−Efull. Intervals are "
        "question-ID clustered percentile intervals, followed by valid/requested replicates; "
        "support counts are means across models.",
        ""]
    scopes = ["global"]
    if dataset["subjects"]:
        scopes += ["subject_standardised"] + list(dataset["groups"])
    for scope in scopes:
        lines.extend([f"## {scope}", "",
                      row(["Mode", "Raw ΔAUROC", "Controlled ΔAUROC", "Exact-paired ΔAUROC",
                           "Controlled accuracy gap (A−E)", "Selected distinct IDs"]),
                      row(["---"] * 6)])
        for mode in modes:
            keys = ("raw_auroc", "controlled_auroc", "paired_auroc", "controlled_accuracy",
                    "n_selected_distinct_ids")
            lines.append(row([mode] + [fmt(scope, mode, k) for k in keys]))
        lines.extend(["", row(["Mode / pool", "Accuracy", "AUROC", "Adaptive ECE"]),
                      row(["---"] * 4)])
        for mode in modes:
            for pool in ("Efull", "Afull", "Eselected", "Aselected"):
                lines.append(row([f"{mode} / {pool}"]
                                 + [fmt(scope, mode, f"{pool}_{m}") for m in METRICS]))
        lines.extend(["", row(["Mode", "African-selection ΔAUROC", "English-selection ΔAUROC",
                               "Controlled ΔECE", "Exact-paired accuracy gap (A−E)",
                               "Fraction weak strata"]),
                      row(["---"] * 6)])
        for mode in modes:
            keys = ("African_selection_auroc", "English_selection_auroc", "controlled_ece",
                    "paired_accuracy", "weak_match")
            lines.append(row([mode] + [fmt(scope, mode, k) for k in keys]))
        lines.append("")
    if dataset["subjects"]:
        lines.extend(["## Subject mix of original global English hard tails", "",
                      row(["Subject", "Fixed benchmark weight", "Adaptive selected share",
                           "Outer selected share"]),
                      row(["---"] * 4)])
        for s, w in dataset["group_weights"].items():
            lines.append(row([s, f"{w:.4f}", fmt("global", "adaptive", "selected_share_" + s),
                              fmt("global", "outer-crossfit", "selected_share_" + s)]))
    lines.extend(["", "Full model-by-subject results, all scalar decompositions and diagnostics "
                  "are in estimates.csv; selected IDs and per-fold diagnostics are in "
                  "selection_details.json; every bootstrap sample is in bootstrap.npz."])
    (output / "report.md").write_text("\n".join(lines)+"\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20260915)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tasks", choices=["both", "afrimmlu", "afrixnli"], default="both")
    ap.add_argument("--out", default="results/analysis/response/subject_support")
    args = ap.parse_args()
    configs = []
    if args.tasks in ("both", "afrimmlu"):
        configs.append({"path": "results/analysis/items_lad10_afrimmlu_tp.csv",
                        "subject_path": "results/analysis/afrimmlu_id_subject.csv",
                        "task": "afrimmlu"})
    if args.tasks in ("both", "afrixnli"):
        configs.append({"path": "results/analysis/items_cap7_afrixnli_tp.csv",
                        "subject_path": None, "task": "afrixnli"})
    start = time.monotonic()
    datasets = [load_dataset(**config) for config in configs]
    point_details = [evaluate(d, point=True) for d in datasets]
    for d in datasets:
        print(f"{d['task']}: {len(d['ids'])} common IDs, {len(d['models'])} models", flush=True)
    # Spawn deterministic independent per-replicate seeds; order is invariant to workers.
    seeds = [int(s.generate_state(1)[0])
             for s in np.random.SeedSequence(args.seed).spawn(args.n_boot)]
    all_boot = [[] for _ in datasets]
    if args.workers == 1:
        global _WORK_DATASETS
        _WORK_DATASETS = datasets
        iterator = map(run_replicate, seeds)
        pool = None
    else:
        pool = mp.get_context("spawn").Pool(args.workers, initializer=init_worker,
                                            initargs=(configs,))
        iterator = pool.imap(run_replicate, seeds, chunksize=5)
    try:
        for i, results in enumerate(iterator):
            for j, values in enumerate(results):
                all_boot[j].append(values)
            if (i+1) % min(100, max(1,args.n_boot)) == 0:
                print(f"bootstrap {i+1}/{args.n_boot}; "
                      f"elapsed={time.monotonic()-start:.1f}s", flush=True)
    finally:
        if pool:
            pool.close()
            pool.join()
    for config, d, (point, details), boot in zip(configs, datasets, point_details, all_boot):
        metadata = {"inputs": [p for p in (config["path"], config["subject_path"]) if p],
                    "seed": args.seed, "n_boot": args.n_boot, "fold_seed": 0, "n_folds": 5,
                    "min_english_rows_exclusive": MIN_ENGLISH_ROWS, "weak_gap_diagnostic": WEAK_GAP}
        save_results(d, point, details, boot, Path(args.out)/d["task"], metadata)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
