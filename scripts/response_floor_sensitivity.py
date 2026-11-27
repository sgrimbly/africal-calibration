#!/usr/bin/env python3
"""Answer-accuracy floor and model-size sensitivity of the African-English contrasts.

Raw, adaptive hard-tail and five-fold held-out comparisons per African model/language
cell, averaged over the cells that pass each accuracy threshold within each model-size
stratum. Cells qualify once, on observed accuracy over the shared question IDs. The
selectors reproduce matched_accuracy_bootstrap; failed selections stay nonestimable.

    python -m scripts.response_floor_sensitivity --n-boot 2000 \
        --out results/analysis/response/floor
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts import matched_accuracy_bootstrap as matched

THRESHOLDS = ("all", "above_chance", "chance_plus_0.05", "chance_plus_0.10",
              "accuracy_ge_0.50")
STRATA = ("core_ge7B", "available_ge14B", "32B_only")
MODES = ("raw", "adaptive", "outer-crossfit")
METRICS = ("afr_acc", "eng_acc", "afr_auroc", "eng_auroc", "afr_ece", "eng_ece",
           "afr_mean_conf", "eng_mean_conf", "dAUROC", "dECE", "acc_gap", "abs_acc_gap",
           "n_afr_rows", "n_eng_rows", "n_afr_ids", "n_eng_ids")


def model_size(model):
    found = re.search(r"(?:^|-)(\d+(?:\.\d+)?)[bB](?:-|$)", model)
    if found is None:
        raise ValueError(f"Cannot determine model size: {model}")
    return float(found.group(1))


def qualifies(accuracy, chance, threshold):
    if threshold == "all":
        return True
    if threshold == "accuracy_ge_0.50":
        return accuracy >= 0.50
    excess = {"above_chance": 0.0, "chance_plus_0.05": 0.05,
              "chance_plus_0.10": 0.10}[threshold]
    return accuracy > chance + excess


def in_stratum(model, stratum):
    size = model_size(model)
    if stratum == "32B_only":
        return size == 32
    return size >= {"core_ge7B": 7, "available_ge14B": 14}[stratum]


def load_cells(path, expected_rotations):
    cells, seen = {}, set()
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            model, lang = row["model"], row["lang"]
            item, rotation = int(row["id"]), int(row["rotation"])
            if not 0 <= rotation < expected_rotations:
                raise ValueError(f"Unexpected rotation {rotation} in {path}")
            if lang != "eng" and lang not in matched.TIER:
                raise ValueError(f"Unknown language {lang}")
            conf, correct = float(row["conf"]), int(row["correct"])
            if not np.isfinite(conf) or not 0 <= conf <= 1 or correct not in (0, 1):
                raise ValueError(f"Invalid record: {row}")
            key = model, lang, item, rotation
            if key in seen:
                raise ValueError(f"Duplicate record: {key}")
            seen.add(key)
            by_id = cells.setdefault((model, lang), {})
            by_id.setdefault(item, []).append((rotation, conf, correct))
    for by_id in cells.values():
        for item in by_id:
            by_id[item] = [(conf, correct) for _, conf, correct in sorted(by_id[item])]
    return cells


@dataclass
class WeightedCell:
    """Confidence-sorted rows plus ID sufficient statistics for integer bootstrap weights."""
    conf: np.ndarray
    correct: np.ndarray
    row_id: np.ndarray
    id_n: np.ndarray
    id_correct: np.ndarray
    group_starts: np.ndarray

    @classmethod
    def from_records(cls, by_id, ids):
        row_id, conf, correct = [], [], []
        for index, item in enumerate(ids):
            for c, y in by_id[int(item)]:
                row_id.append(index)
                conf.append(c)
                correct.append(y)
        row_id, conf, correct = np.array(row_id), np.array(conf), np.array(correct)
        order = np.argsort(conf, kind="stable")
        groups = np.r_[0, np.flatnonzero(np.diff(conf[order])) + 1]
        return cls(conf[order], correct[order], row_id[order],
                   np.bincount(row_id, minlength=len(ids)),
                   np.bincount(row_id, weights=correct, minlength=len(ids)), groups)

    def evaluate(self, weights):
        """Return B x (accuracy, AUROC, adaptive ECE, mean conf, n rows, n IDs)."""
        weights = np.asarray(weights)
        w = weights[:, self.row_id]
        n = w.sum(axis=1)
        positive = w @ self.correct
        negative = n - positive
        with np.errstate(divide="ignore", invalid="ignore"):
            acc = positive / n
            mean_conf = (w @ self.conf) / n
            group_n = np.add.reduceat(w, self.group_starts, axis=1)
            group_pos = np.add.reduceat(w * self.correct, self.group_starts, axis=1)
            cumulative = np.cumsum(group_n, axis=1)
            rank = cumulative - (group_n - 1) / 2
            area = (((rank * group_pos).sum(axis=1) - positive * (positive + 1) / 2)
                    / (positive * negative))

            # Empirical NumPy linear quantiles of the repeated-row sample. Binary
            # search the cumulative integer weights for each quantile's two ranks.
            cumulative_rows = np.cumsum(w, axis=1)
            quantile_pos = np.maximum(n[:, None] - 1, 0) * np.linspace(0, 1, 16)[None, 1:-1]
            low_rank = np.floor(quantile_pos).astype(int)
            high_rank = np.ceil(quantile_pos).astype(int)
            low_index = batched_lower_bound(cumulative_rows, low_rank + 1)
            high_index = batched_lower_bound(cumulative_rows, high_rank + 1)
            edges = self.conf[low_index] + (quantile_pos - low_rank) * (
                self.conf[high_index] - self.conf[low_index])
            positions = np.searchsorted(self.conf, edges, side="left")
            # Reference ECE deduplicates [0, quantile edges, 1]. An interior
            # quantile equal to the upper endpoint is removed, so confidence=1
            # stays in the last nonempty bin rather than creating a new bin.
            positions[edges >= 1.0] = len(self.conf)
            gap_cum = np.pad(np.cumsum(w * (self.correct - self.conf), axis=1), ((0, 0), (1, 0)))
            boundaries = np.concatenate([np.zeros((len(w), 1), dtype=int), positions,
                                         np.full((len(w), 1), len(self.conf), dtype=int)], axis=1)
            gap_at_edges = np.take_along_axis(gap_cum, boundaries, axis=1)
            ece = np.abs(np.diff(gap_at_edges, axis=1)).sum(axis=1) / n
        result = np.column_stack([acc, area, ece, mean_conf, n, (weights > 0).sum(axis=1)])
        result[n == 0, :4] = np.nan
        return result


def batched_lower_bound(sorted_rows, targets):
    lo = np.zeros(targets.shape, dtype=int)
    hi = np.full(targets.shape, sorted_rows.shape[1], dtype=int)
    while np.any(lo < hi):
        mid = (lo + hi) // 2
        values = np.take_along_axis(sorted_rows, np.minimum(mid, sorted_rows.shape[1] - 1),
                                    axis=1)
        right = (mid < sorted_rows.shape[1]) & (values < targets)
        lo = np.where((lo < hi) & right, mid + 1, lo)
        hi = np.where((lo < hi) & ~right, mid, hi)
    return np.minimum(lo, sorted_rows.shape[1] - 1)


def draw_weights(draw, n_ids):
    result = np.zeros((len(draw), n_ids), dtype=np.int32)
    np.add.at(result, (np.arange(len(draw))[:, None], draw), 1)
    return result


def adaptive_weights(eng, target_acc, ordered_draw, min_n=100):
    cumulative_n = np.cumsum(eng.id_n[ordered_draw], axis=1)
    cumulative_correct = np.cumsum(eng.id_correct[ordered_draw], axis=1)
    reached = (cumulative_n > min_n) & (cumulative_correct >= target_acc[:, None] * cumulative_n)
    end = np.where(reached.any(axis=1), reached.argmax(axis=1), ordered_draw.shape[1] - 1)
    selected = np.arange(ordered_draw.shape[1])[None, :] <= end[:, None]
    result = np.zeros((len(ordered_draw), len(eng.id_n)), dtype=np.int32)
    np.add.at(result, (np.arange(len(ordered_draw))[:, None], ordered_draw), selected)
    return result


def heldout_weights(eng, afr, weights, difficulty, fold_ids, n_folds=5, min_n=100):
    """Fit complete-tie donor score cutoffs on other folds; apply to each held-out fold."""
    order = np.argsort(difficulty, kind="stable")
    sorted_scores = difficulty[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1]
    cutoffs = sorted_scores[starts]
    selected = np.zeros_like(weights)
    valid = np.ones(len(weights), dtype=bool)
    learned = np.full((len(weights), n_folds), np.nan)
    for fold in range(n_folds):
        test = fold_ids == fold
        training = weights * (~test)[None, :]
        afr_n = training @ afr.id_n
        with np.errstate(divide="ignore", invalid="ignore"):
            target = (training @ afr.id_correct) / afr_n
        n = np.cumsum(np.add.reduceat(training[:, order] * eng.id_n[order], starts, axis=1),
                      axis=1)
        correct = np.cumsum(np.add.reduceat(training[:, order] * eng.id_correct[order], starts,
                                            axis=1), axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            mismatch = np.abs(correct / n - target[:, None])
        mismatch[(n <= min_n) | ~np.isfinite(mismatch)] = np.inf
        fitted = mismatch.argmin(axis=1)
        cutoff = cutoffs[fitted]
        fold_selected = weights * (test[None, :] & (difficulty[None, :] <= cutoff[:, None]))
        test_present = (weights[:, test].sum(axis=1) > 0)
        fit_ok = np.isfinite(mismatch[np.arange(len(weights)), fitted])
        valid &= ~test_present | (fit_ok & (fold_selected.sum(axis=1) > 0))
        selected += fold_selected
        learned[:, fold] = np.where(test_present, cutoff, np.nan)
    return selected, valid, learned


def combine(afr, eng):
    return np.column_stack([afr[:, 0], eng[:, 0], afr[:, 1], eng[:, 1], afr[:, 2], eng[:, 2],
                            afr[:, 3], eng[:, 3], afr[:, 1] - eng[:, 1], afr[:, 2] - eng[:, 2],
                            eng[:, 0] - afr[:, 0], np.abs(eng[:, 0] - afr[:, 0]),
                            afr[:, 4], eng[:, 4], afr[:, 5], eng[:, 5]])


def interval(values, diagnostic_count=False):
    finite = np.isfinite(values[1:])
    if finite.any():
        low, high = np.quantile(values[1:][finite], [0.025, 0.975])
    else:
        low, high = np.nan, np.nan
    if diagnostic_count:
        # Distinct-ID counts shrink under resampling alone, so they get no interval.
        low = high = np.nan
    return float(values[0]), float(low), float(high), int(finite.sum())


def write_csv(path, rows):
    if rows:
        with open(path, "w", newline="") as handle:
            writer = csv.DictWriter(handle, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def run_task(path, task, chance, rotations, args):
    cells = load_cells(path, rotations)
    models = sorted({model for model, _ in cells})
    # Support is frozen across all source models/languages, including English.
    ids = np.asarray(sorted(set.intersection(*(set(value) for value in cells.values()))))
    if len(ids) < args.n_folds * 2:
        raise ValueError("Insufficient common question IDs")
    fold_map = matched.make_fold_map(ids, args.n_folds, args.seed)
    fold_ids = np.array([fold_map[int(item)] for item in ids])
    rng = np.random.default_rng(args.seed)
    draw = np.vstack([np.arange(len(ids)), rng.integers(0, len(ids), (args.n_boot, len(ids)))])
    weights = draw_weights(draw, len(ids))
    # Donor difficulty excludes the target model and keeps every English rotation.
    donor_rows = {model: {"eng": cells[(model, "eng")]} for model in models}
    donor_scores = {model: matched.crossfit_difficulty(donor_rows, model) for model in models}
    difficulty = {model: np.array([donor_scores[model][int(item)] for item in ids])
                  for model in models}
    eligible_rows, cell_rows, cell_results, point_folds = [], [], {}, []
    for model in models:
        english = WeightedCell.from_records(cells[(model, "eng")], ids)
        sorted_draw = np.take_along_axis(
            draw, np.argsort(difficulty[model][draw], axis=1, kind="stable"), axis=1)
        raw_eng = np.concatenate([english.evaluate(weights[start:start + args.batch_size])
                                  for start in range(0, len(weights), args.batch_size)])
        for lang in sorted(lang for m, lang in cells if m == model and lang != "eng"):
            by_id = cells[(model, lang)]
            african = WeightedCell.from_records(by_id, ids)
            source_y = [y for block in by_id.values() for _, y in block]
            observed_acc = float(african.id_correct.sum() / african.id_n.sum())
            row = dict(task=task, model=model, size_b=model_size(model), lang=lang,
                       source_n_ids=len(by_id), source_n_rows=len(source_y),
                       source_accuracy=float(np.mean(source_y)),
                       shared_n_ids=len(ids), shared_n_rows=int(african.id_n.sum()),
                       shared_accuracy=observed_acc, chance=chance,
                       chance_excess=observed_acc - chance)
            row.update({name: qualifies(observed_acc, chance, name) for name in THRESHOLDS})
            row.update({f"source_{name}": qualifies(float(np.mean(source_y)), chance, name)
                        for name in THRESHOLDS})
            eligible_rows.append(row)
            results = {mode: [] for mode in MODES}
            for start in range(0, len(weights), args.batch_size):
                stop = start + args.batch_size
                w = weights[start:stop]
                afr_metrics = african.evaluate(w)
                results["raw"].append(combine(afr_metrics, raw_eng[start:stop]))
                adapt = adaptive_weights(english, afr_metrics[:, 0], sorted_draw[start:stop])
                results["adaptive"].append(combine(afr_metrics, english.evaluate(adapt)))
                held, valid, learned = heldout_weights(english, african, w, difficulty[model],
                                                       fold_ids, args.n_folds)
                eng_held = english.evaluate(held)
                eng_held[~valid] = np.nan
                results["outer-crossfit"].append(combine(afr_metrics, eng_held))
                if start == 0:
                    for fold, cutoff in enumerate(learned[0]):
                        point_folds.append(dict(task=task, model=model, lang=lang, fold=fold,
                                                donor_cutoff=cutoff))
            for mode in MODES:
                values = np.concatenate(results[mode])
                cell_results[(model, lang, mode)] = values
                row = dict(task=task, model=model, lang=lang, mode=mode)
                for metric_index, metric in enumerate(METRICS):
                    pt, lo, hi, count = interval(values[:, metric_index],
                                                 diagnostic_count=metric.endswith("_ids"))
                    row.update({metric: pt, f"{metric}_lo95": lo, f"{metric}_hi95": hi,
                                f"{metric}_valid_boot": count})
                row["point_status"] = ("nan" if not np.all(np.isfinite(values[0])) else
                                       "gap>0.05" if abs(row["acc_gap"]) > 0.05 else
                                       "gap>0.02" if abs(row["acc_gap"]) > 0.02 else "gap<=0.02")
                cell_rows.append(row)
        print(f"{task}: completed {model}", flush=True)
    group_rows, membership_rows = [], []
    for stratum in STRATA:
        stratum_cells = [row for row in eligible_rows if in_stratum(row["model"], stratum)]
        for threshold in THRESHOLDS:
            qualified = [row for row in stratum_cells if row[threshold]]
            for row in stratum_cells:
                membership_rows.append(dict(task=task, stratum=stratum, threshold=threshold,
                                            model=row["model"], lang=row["lang"],
                                            qualifies=row[threshold],
                                            accuracy=row["shared_accuracy"],
                                            source_qualifies=row[f"source_{threshold}"]))
            for mode in MODES:
                base = dict(task=task, stratum=stratum, threshold=threshold, mode=mode,
                            n_available_cells=len(stratum_cells), n_cells=len(qualified),
                            n_models=len({row["model"] for row in qualified}),
                            n_languages=len({row["lang"] for row in qualified}),
                            n_source_qualifying=sum(row[f"source_{threshold}"]
                                                    for row in stratum_cells),
                            shared_n_ids=len(ids))
                if qualified:
                    values = np.stack([cell_results[(row["model"], row["lang"], mode)]
                                       for row in qualified])
                    # A non-estimable cell makes the group mean NaN.
                    pooled = np.mean(values, axis=0)
                    gap = values[:, 0, METRICS.index("acc_gap")]
                    base.update(n_point_estimable=int(np.isfinite(values[:, 0]).all(axis=1).sum()),
                                n_point_gap_gt_0_02=int((np.abs(gap) > 0.02).sum()),
                                n_point_gap_gt_0_05=int((np.abs(gap) > 0.05).sum()),
                                max_point_abs_gap=float(np.nanmax(np.abs(gap))),
                                min_point_eng_ids=float(np.nanmin(
                                    values[:, 0, METRICS.index("n_eng_ids")])))
                else:
                    pooled = np.full((args.n_boot + 1, len(METRICS)), np.nan)
                    base.update(n_point_estimable=0, n_point_gap_gt_0_02=0, n_point_gap_gt_0_05=0,
                                max_point_abs_gap=np.nan, min_point_eng_ids=np.nan)
                for metric_index, metric in enumerate(METRICS):
                    pt, lo, hi, count = interval(pooled[:, metric_index],
                                                 diagnostic_count=metric.endswith("_ids"))
                    status = ("no cells" if not qualified else
                              "nan" if not np.isfinite(pt) else
                              "partial" if count < args.n_boot else
                              "count" if metric.endswith("_ids") else "ok")
                    group_rows.append({**base, "metric": metric, "estimate": pt, "lo95": lo,
                                       "hi95": hi, "valid_boot": count,
                                       "requested_boot": args.n_boot, "status": status})
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / f"{task}_eligibility.csv", eligible_rows)
    write_csv(args.out / f"{task}_membership.csv", membership_rows)
    write_csv(args.out / f"{task}_cells.csv", cell_rows)
    write_csv(args.out / f"{task}_summary.csv", group_rows)
    write_csv(args.out / f"{task}_heldout_cutoffs.csv", point_folds)
    keys = list(cell_results)
    np.savez_compressed(args.out / f"{task}_bootstrap.npz",
                        values=np.stack([cell_results[key] for key in keys]),
                        keys=np.asarray(keys), metrics=np.asarray(METRICS), shared_ids=ids,
                        draw=draw, fold_ids=fold_ids)
    return dict(task=task, source=path, source_models=models, shared_n_ids=len(ids),
                core_ge7B_models=[m for m in models if in_stratum(m, "core_ge7B")],
                available_ge14B_models=[m for m in models if in_stratum(m, "available_ge14B")],
                only32B_models=[m for m in models if in_stratum(m, "32B_only")]), group_rows


def markdown_report(metadata, rows, args):
    lines = ["# Answer-accuracy floor and stronger-model sensitivity", "",
             f"Question-ID bootstrap: B={args.n_boot}, seed={args.seed}. "
             "Positive ΔAUROC means higher African than English AUROC; positive ΔECE means "
             "worse African ECE. Cell metrics are in *_cells.csv, threshold membership in "
             "*_membership.csv and group summaries in *_summary.csv.", ""]
    for task_meta in metadata:
        task = task_meta["task"]
        core = task_meta["core_ge7B_models"]
        lines += [f"## {task}", "",
                  f"Source: `{task_meta['source']}`; {task_meta['shared_n_ids']} IDs shared "
                  "across every source model/language.",
                  f"≥7B models ({len(core)}): {', '.join(core)}. "
                  f"≥14B models: {', '.join(task_meta['available_ge14B_models'])}. "
                  f"Exactly 32B: {', '.join(task_meta['only32B_models'])}.", "",
                  "| Model stratum | Accuracy threshold | Cells | Raw ΔAUROC [95% CI] "
                  "| Adaptive ΔAUROC [95% CI] | Held-out ΔAUROC [95% CI] "
                  "| Held-out mean gap Eng−Afr / max abs gap |",
                  "|---|---|---:|---|---|---|---|"]
        lookup = {(row["stratum"], row["threshold"], row["mode"], row["metric"]): row
                  for row in rows if row["task"] == task}
        for stratum in STRATA:
            for threshold in THRESHOLDS:
                a = lookup[(stratum, threshold, "adaptive", "dAUROC")]
                values = []
                for mode in MODES:
                    row = lookup[(stratum, threshold, mode, "dAUROC")]
                    if np.isfinite(row["estimate"]):
                        values.append(f"{row['estimate']:+.3f} "
                                      f"[{row['lo95']:+.3f}, {row['hi95']:+.3f}]")
                    else:
                        values.append("n/a")
                gap = lookup[(stratum, threshold, "outer-crossfit", "acc_gap")]
                lines.append(f"| {stratum} | {threshold} | {a['n_cells']} | {' | '.join(values)} "
                             f"| {gap['estimate']:+.3f} / {gap['max_point_abs_gap']:.3f} |")
        task_rows = [row for row in rows if row["task"] == task]
        minimum_valid = min(row["valid_boot"] for row in task_rows)
        lines += ["", "Smallest complete-cell bootstrap count across all listed strata/metrics: "
                  f"{minimum_valid}/{args.n_boot}. Intervals exclude failed full-stratum "
                  "replicates; per-metric counts are in the summary CSV.", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20260915)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--tasks", default="afrimmlu,afrixnli")
    ap.add_argument("--include-lad10", action="store_true",
                    help="Also run the ten-model AfriMMLU file, which includes 14B")
    ap.add_argument("--out", type=Path,
                    default=Path("results/analysis/response/floor"))
    args = ap.parse_args()
    specifications = {"afrimmlu": ("results/analysis/items_cap7_afrimmlu_tp.csv", 0.25, 4),
                      "afrixnli": ("results/analysis/items_cap7_afrixnli_tp.csv", 1 / 3, 3)}
    tasks = [task for task in args.tasks.split(",") if task]
    if args.include_lad10:
        specifications["afrimmlu_lad10_secondary"] = (
            "results/analysis/items_lad10_afrimmlu_tp.csv", 0.25, 4)
        tasks.append("afrimmlu_lad10_secondary")
    args.out.mkdir(parents=True, exist_ok=True)
    metadata, rows = [], []
    for task in tasks:
        path, chance, rotations = specifications[task]
        meta, new_rows = run_task(path, task, chance, rotations, args)
        metadata.append(meta)
        rows.extend(new_rows)
    payload = dict(n_boot=args.n_boot, seed=args.seed, n_folds=args.n_folds,
                   batch_size=args.batch_size, thresholds=THRESHOLDS, strata=STRATA,
                   metrics=METRICS, tasks=metadata)
    (args.out / "metadata.json").write_text(json.dumps(payload, indent=2) + "\n")
    (args.out / "report.md").write_text(markdown_report(metadata, rows, args))
    print(f"wrote {args.out / 'report.md'}")


if __name__ == "__main__":
    main()
