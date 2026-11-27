#!/usr/bin/env python3
"""Compare token-probability and verbalised prompts, each scored against its own answer.

Accuracy, parse rates, answer agreement, AUROC and 15-bin adaptive ECE per model and
language, with a question-ID bootstrap shared across models, prompts, rotations and
language copies. Parse rates and answer agreement need the raw JSONL outputs; a row
missing from the CSVs is not counted as a failed prompt.

    python -m scripts.response_prompt_audit --n-boot 2000
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np

TASK_OPTIONS = {"afrimmlu": 4, "afrixnli": 3}
ARM_NAMES = {"token_prob": "tp", "verbalised": "vb"}
METRICS = ("accuracy", "mean_confidence", "auroc", "adaptive_ece")


class Record(NamedTuple):
    conf: float | None
    correct: int | None
    pred: int | None = None
    gold: int | None = None
    raw: bool = False


def parsed(r):
    return r.conf is not None and r.correct is not None


def validate_raw(r):
    """Fail on corrupted prediction/gold/rotation records; drop redundant shifts."""
    task = r["task"]
    k = TASK_OPTIONS[task]
    rot = r["rotation"]
    if not isinstance(rot, int) or rot < 0:
        raise ValueError(f"Invalid rotation: {rot}")
    if rot >= k:
        return None
    pred, gold, conf, y = (r.get(x) for x in ("pred", "answer_idx", "confidence", "correct"))
    if gold not in range(k):
        raise ValueError(f"Invalid gold option: {gold}")
    if pred is not None and (pred not in range(k) or y != int(pred == gold)):
        raise ValueError("Prediction/correctness mismatch")
    if pred is None and y not in (None, 0):
        raise ValueError("Missing answer cannot be correct")
    if conf is not None and (not np.isfinite(conf) or not 0 <= conf <= 1):
        raise ValueError("Invalid confidence")
    # Accuracy of a parsed answer remains available if its confidence is missing.
    return Record(conf, y if pred is not None else None, pred, gold, True)


def load_data(analysis_dir, raw_dirs):
    """Union saved primary-task CSVs and raw data; exact duplicate rows count once."""
    data = {"tp": {}, "vb": {}}
    provenance = []
    patterns = ["items_*_afrimmlu_tp.csv", "items_*_afrimmlu_verb.csv",
                "items_*_afrixnli_tp.csv", "items_*_afrixnli_verb.csv"]
    paths = sorted({p for pat in patterns for p in analysis_dir.glob(pat)})
    for path in paths:
        task = next(t for t in TASK_OPTIONS if f"_{t}_" in path.name)
        arm = "vb" if path.stem.endswith("_verb") else "tp"
        n = 0
        for r in csv.DictReader(path.open()):
            n += 1
            rot = int(r["rotation"])
            if rot >= TASK_OPTIONS[task]:
                continue
            if rot < 0:
                raise ValueError(f"Negative rotation in {path}")
            key = (task, r["model"], r["lang"], int(r["id"]), rot)
            rec = Record(float(r["conf"]), int(r["correct"]))
            if not np.isfinite(rec.conf) or not 0 <= rec.conf <= 1 or rec.correct not in (0, 1):
                raise ValueError(f"Invalid CSV row: {key}")
            if key in data[arm]:
                if data[arm][key] != rec:
                    raise ValueError(f"Conflicting derived row: {path}, {key}")
            data[arm][key] = rec
        provenance.append({"path": str(path), "rows": n, "type": "derived_csv"})
    gold = {}
    raw_seen = {"tp": set(), "vb": set()}
    for path in sorted({p for d in raw_dirs for p in d.glob("*.jsonl")}):
        n, used = 0, 0
        for line in path.open():
            n += 1
            r = json.loads(line)
            if r.get("task") not in TASK_OPTIONS or r.get("arm") not in ARM_NAMES:
                continue
            if r.get("instruction_language", "en") != "en":
                continue
            arm, rec = ARM_NAMES[r["arm"]], validate_raw(r)
            if rec is None:
                continue
            key = (r["task"], r["model"].split("/")[-1], r["lang"], int(r["id"]), r["rotation"])
            # Unrotate the gold option; check it across prompts/models/languages.
            gold_key = (r["task"], int(r["id"]))
            orig_gold = (rec.gold + r["rotation"]) % TASK_OPTIONS[r["task"]]
            if gold_key in gold and gold[gold_key] != orig_gold:
                raise ValueError(f"Gold/rotation alignment mismatch at {key}")
            gold[gold_key] = orig_gold
            old = data[arm].get(key)
            if key in raw_seen[arm]:
                if old != rec:
                    raise ValueError(f"Conflicting raw duplicate at {path}: {key}")
                continue
            if old is not None and (old.conf != rec.conf or old.correct != rec.correct):
                raise ValueError(f"Raw/CSV disagreement at {path}: {key}")
            data[arm][key] = rec
            raw_seen[arm].add(key)
            used += 1
        if used:
            provenance.append({"path": str(path), "rows": n, "used_rows": used,
                               "type": "raw_jsonl"})
    return data, provenance


def bootstrap_weights(ids, n_boot, seed):
    """One multinomial draw shared across all cells; first row is the point sample."""
    ids = np.asarray(sorted(set(ids)), dtype=int)
    rng = np.random.default_rng(seed)
    w = np.vstack([np.ones(len(ids), dtype=np.int32),
                   rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=n_boot)])
    return ids, w.astype(np.int32)


def weighted_metrics(conf, correct, row_ids, weights, batch_size=100, n_bins=15):
    """Accuracy, mean confidence, AUROC and adaptive ECE for each row of integer weights.

    Tied confidences get half credit in AUROC; quantile bins are re-estimated from each
    resampled distribution, matching explicit repeated-row expansion.
    """
    conf, correct, row_ids = map(np.asarray, (conf, correct, row_ids))
    out = np.full((len(weights), 4), np.nan)
    if len(conf) == 0:
        return out
    order = np.argsort(conf, kind="stable")
    c, y, ids = conf[order], correct[order], row_ids[order]
    starts = np.r_[0, np.flatnonzero(np.diff(c)) + 1]
    quantiles = np.arange(1, n_bins) / n_bins
    for a in range(0, len(weights), batch_size):
        w = weights[a:a + batch_size, ids].astype(float)
        totals = w.sum(axis=1)
        positive = np.add.reduceat(w * y, starts, axis=1)
        negative = np.add.reduceat(w * (1 - y), starts, axis=1)
        np_, nn_ = positive.sum(axis=1), negative.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            acc = np_ / totals
            mean_c = (w @ c) / totals
            auc = (np.sum(positive * (np.cumsum(negative, axis=1) - negative / 2), axis=1)
                   / (np_ * nn_))
        cw = np.cumsum(w, axis=1)
        residual = np.column_stack([np.zeros(len(w)), np.cumsum(w * (c - y), axis=1)])
        ec = np.full(len(w), np.nan)
        for j, n in enumerate(totals.astype(int)):
            if n == 0:
                continue
            ranks = (n - 1) * quantiles
            low, high = np.floor(ranks).astype(int), np.ceil(ranks).astype(int)
            cl = c[np.searchsorted(cw[j], low, side="right")]
            ch = c[np.searchsorted(cw[j], high, side="right")]
            edges = cl + (ranks - low) * (ch - cl)
            # unique() mirrors metrics._bin_stats including confidence 0/1 piles.
            edges = np.unique(np.r_[0.0, edges, 1.0])
            cuts = np.r_[0, np.searchsorted(c, edges[1:-1], side="left"), len(c)]
            ec[j] = np.abs(np.diff(residual[j, cuts])).sum() / n
        out[a:a + len(w)] = np.column_stack([acc, mean_c, auc, ec])
    return out


def ratio_by_id(numerator, denominator, row_ids, weights):
    n = np.bincount(row_ids, weights=numerator, minlength=weights.shape[1])
    d = np.bincount(row_ids, weights=denominator, minlength=weights.shape[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        return (weights @ n) / (weights @ d)


def estimates(values):
    values = np.asarray(values)
    valid = values[1:][np.isfinite(values[1:])]
    return {"estimate": float(values[0]),
            "lo": float(np.percentile(valid, 2.5)) if len(valid) else float("nan"),
            "hi": float(np.percentile(valid, 97.5)) if len(valid) else float("nan"),
            "valid_bootstrap_replicates": len(valid)}


def add_result(rows, base, metrics):
    for metric, values in metrics.items():
        rows.append(dict(base, metric=metric, **estimates(values)))


def array_metrics(keys, recs, indices, weights):
    return weighted_metrics([recs[k].conf for k in keys], [recs[k].correct for k in keys],
                            [indices[k[3]] for k in keys], weights)


def analyse(data, n_boot=2000, seed=20260915):
    results, summaries, pair_counts, arms, raw_counts = [], [], [], [], []
    boot_cells = {}
    for task_index, task in enumerate(TASK_OPTIONS):
        all_keys = sorted(k for k in data["tp"].keys() | data["vb"].keys() if k[0] == task)
        ids, weights = bootstrap_weights([k[3] for k in all_keys], n_boot, seed + task_index)
        indices = {int(v): i for i, v in enumerate(ids)}
        cells = sorted({k[1:3] for k in all_keys})
        task_groups = defaultdict(list)
        for k in all_keys:
            task_groups[k[1:3]].append(k)
        for cell_i, (model, lang) in enumerate(cells):
            if cell_i == 0 or cells[cell_i - 1][0] != model:
                print(f"{task}: auditing model {model} ({cell_i + 1}/{len(cells)} cells)",
                      flush=True)
            base = {"task": task, "model": model, "language": lang,
                    "group": "English" if lang == "eng" else "African",
                    "aggregation": "single_model_language"}
            keys = task_groups[model, lang]
            for arm in data:
                observed = [k for k in keys if k in data[arm] and parsed(data[arm][k])]
                if observed:
                    vals = array_metrics(observed, data[arm], indices, weights)
                    add_result(arms, dict(base, arm=arm, population="own_parseable_confidence",
                                          n_rows=len(observed),
                                          n_question_ids=len({k[3] for k in observed})),
                               dict(zip(METRICS, vals.T)))
                raw = [k for k in keys if k in data[arm] and data[arm][k].raw]
                if raw:
                    rr = [data[arm][k] for k in raw]
                    ii = [indices[k[3]] for k in raw]
                    answer_ok = np.array([r.pred is not None for r in rr])
                    confidence_ok = np.array([parsed(r) for r in rr])
                    correct = np.array([r.correct or 0 for r in rr])
                    ones = np.ones(len(raw))
                    metrics = {
                        "answer_parse_rate": ratio_by_id(answer_ok, ones, ii, weights),
                        "answer_and_confidence_parse_rate": ratio_by_id(confidence_ok, ones, ii,
                                                                        weights),
                        "accuracy_invalid_wrong": ratio_by_id(correct, ones, ii, weights),
                        "accuracy_parsed_answer": ratio_by_id(correct, answer_ok, ii, weights),
                    }
                    n_ids = len({k[3] for k in raw})
                    raw_counts.append(dict(base, arm=arm, n_prompted=len(raw),
                                           n_answer_parsed=int(answer_ok.sum()),
                                           n_confidence_parsed=int(confidence_ok.sum()),
                                           n_question_ids=n_ids))
                    add_result(results, dict(base, arm=arm, population="raw_prompted",
                                             n_rows=len(raw), n_question_ids=n_ids), metrics)
                    boot_cells[(task, model, lang, "raw_" + arm)] = metrics
            paired = [k for k in keys if all(k in data[a] and parsed(data[a][k]) for a in data)]
            both_raw = [k for k in paired if all(data[a][k].raw for a in data)]
            same = [k for k in both_raw if data["tp"][k].pred == data["vb"][k].pred]
            only = {a: sum(k in data[a] and parsed(data[a][k]) and k not in paired for k in keys)
                    for a in ("tp", "vb")}
            pair_counts.append(dict(base, n_paired_parseable=len(paired),
                                    n_raw_paired_parseable=len(both_raw),
                                    n_same_answer=len(same),
                                    n_question_ids=len({k[3] for k in paired}),
                                    tp_only_parseable=only["tp"], vb_only_parseable=only["vb"]))
            populations = (("paired_parseable", paired), ("same_answer_selected", same))
            for population, chosen in populations:
                if not chosen:
                    continue
                tp = array_metrics(chosen, data["tp"], indices, weights)
                vb = array_metrics(chosen, data["vb"], indices, weights)
                metrics = {f"{arm}_{met}": value for arm, vals in (("tp", tp), ("vb", vb))
                           for met, value in zip(METRICS, vals.T)}
                for i, metric in enumerate(METRICS):
                    metrics[f"vb_minus_tp_{metric}"] = vb[:, i] - tp[:, i]
                if population == "paired_parseable":
                    wrong = weighted_metrics([data["vb"][k].conf for k in chosen],
                                             [data["tp"][k].correct for k in chosen],
                                             [indices[k[3]] for k in chosen], weights)
                    metrics["vb_conf_tp_label_ece_penalty"] = wrong[:, 3] - tp[:, 3]
                    metrics["own_minus_tp_label_ece"] = vb[:, 3] - wrong[:, 3]
                if both_raw and len(both_raw) == len(chosen) and population == "paired_parseable":
                    equal = [data["tp"][k].pred == data["vb"][k].pred for k in chosen]
                    metrics["actual_answer_agreement"] = ratio_by_id(
                        equal, np.ones(len(chosen)), [indices[k[3]] for k in chosen], weights)
                add_result(results, dict(base, arm="paired", population=population,
                                         n_rows=len(chosen),
                                         n_question_ids=len({k[3] for k in chosen})), metrics)
                boot_cells[(task, model, lang, population)] = metrics
        # Equal-weight means of cell metrics, not pooled-row ECE/AUROC.
        subset = {k: v for k, v in boot_cells.items() if k[0] == task}
        groups = defaultdict(list)
        for (_, m, lang, pop), vals in subset.items():
            group = "English" if lang == "eng" else "African"
            groups[(m, group, pop)].append(vals)
        model_values = {}
        for (model, group, pop), entries in sorted(groups.items()):
            mets = set.intersection(*(set(v) for v in entries))
            means = {metric: np.mean([v[metric] for v in entries], axis=0) for metric in mets}
            model_values[model, group, pop] = means
            add_result(summaries, {"task": task, "model": model, "group": group,
                                  "population": pop, "aggregation": "equal_language_mean",
                                  "n_models": 1, "n_cells": len(entries)}, means)
        for group, pop in sorted({(g, p) for _, g, p in model_values}):
            entries = [v for (m, g, p), v in model_values.items() if g == group and p == pop]
            mets = set.intersection(*(set(v) for v in entries))
            means = {metric: np.mean([v[metric] for v in entries], axis=0) for metric in mets}
            add_result(summaries, {"task": task, "model": "ALL_AVAILABLE", "group": group,
                                  "population": pop,
                                  "aggregation": "equal_model_then_language_mean",
                                  "n_models": len(entries),
                                  "n_cells": sum(len(v) for (_, g, p), v in groups.items()
                                                 if g == group and p == pop)}, means)
        # Pooled-row linear rates, sharing question draws across all language copies.
        for model in sorted({k[1] for k in all_keys}):
            for group in ("English", "African"):
                kk = [k for k in all_keys
                      if k[1] == model and (k[2] == "eng") == (group == "English")]
                chosen = [k for k in kk
                          if all(k in data[a] and data[a][k].raw and parsed(data[a][k])
                                 for a in data)]
                if not chosen:
                    continue
                ii = [indices[k[3]] for k in chosen]
                ones = np.ones(len(chosen))
                agree = [data["tp"][k].pred == data["vb"][k].pred for k in chosen]
                met = {"actual_answer_agreement": ratio_by_id(agree, ones, ii, weights)}
                for arm in data:
                    met[arm + "_accuracy"] = ratio_by_id([data[arm][k].correct for k in chosen],
                                                         ones, ii, weights)
                met["vb_minus_tp_accuracy"] = met["vb_accuracy"] - met["tp_accuracy"]
                add_result(summaries, {"task": task, "model": model, "group": group,
                                       "population": "raw_paired_parseable",
                                       "aggregation": "pooled_rows",
                                       "n_models": 1, "n_cells": len({k[2] for k in chosen}),
                                       "n_rows": len(chosen),
                                       "n_question_ids": len({k[3] for k in chosen})}, met)
    return results, summaries, pair_counts, arms, raw_counts


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def clean_json(value):
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean_json(v) for v in value]
    return value


def make_report(out, summaries, n_boot, seed):
    lines = ["# Prompt accuracy and own-answer calibration audit", "",
             f"Bootstrap: {n_boot} replicates, seed {seed} for AfriMMLU and {seed+1} for "
             "AfriXNLI.",
             "Question-ID draws are shared across models, prompts, rotations and parallel "
             "language copies.", "",
             "Calibration uses each prompt's own answer; ECE has 15 adaptive bins. "
             "Group ECE/AUROC values are equal-weight means of cell metrics.", "",
             "## ECE penalty, AfriMMLU paired parseable rows", "",
             "| Group | Models | VB confidence vs TP answer ECE penalty "
             "| Own-answer ECE penalty [95% CI] | Accuracy difference VB − TP [95% CI] |",
             "|---|---:|---:|---:|---:|"]

    def fmt(r):
        return f"{r['estimate']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]"
    for group in ("English", "African"):
        rr = {r["metric"]: r for r in summaries
              if r["task"] == "afrimmlu" and r["model"] == "ALL_AVAILABLE"
              and r["population"] == "paired_parseable" and r["group"] == group}
        lines.append(f"| {group} | {rr['vb_minus_tp_adaptive_ece']['n_models']} "
                     f"| {rr['vb_conf_tp_label_ece_penalty']['estimate']:+.4f} | "
                     f"{fmt(rr['vb_minus_tp_adaptive_ece'])} | {fmt(rr['vb_minus_tp_accuracy'])} |")
    lines += ["", "## Actual answer agreement (raw outputs, pooled rows)", "",
              "| Task | Model | Group | Paired rows | Agreement [95% CI] | TP accuracy "
              "| VB accuracy |",
              "|---|---|---|---:|---:|---:|---:|"]
    groups = sorted({(r["task"], r["model"], r["group"]) for r in summaries
                     if r["aggregation"] == "pooled_rows"})
    for task, model, group in groups:
        rr = {r["metric"]: r for r in summaries
              if r["aggregation"] == "pooled_rows"
              and (r["task"], r["model"], r["group"]) == (task, model, group)}
        ar = rr["actual_answer_agreement"]
        lines.append(f"| {task} | {model} | {group} | {ar['n_rows']} | {fmt(ar)} | "
                     f"{rr['tp_accuracy']['estimate']:.4f} | {rr['vb_accuracy']['estimate']:.4f} |")
    lines += ["", "## Parse sensitivity (equal model then language means)", "",
              "All-prompted accuracy counts an unparseable answer as wrong.", "",
              "| Task | Group | TP parse rate | VB parse rate | TP all-prompted accuracy "
              "| VB all-prompted accuracy |",
              "|---|---|---:|---:|---:|---:|"]
    columns = (("raw_tp", "answer_parse_rate"), ("raw_vb", "answer_parse_rate"),
               ("raw_tp", "accuracy_invalid_wrong"), ("raw_vb", "accuracy_invalid_wrong"))
    for task in TASK_OPTIONS:
        for group in ("English", "African"):
            rr = {(r["population"], r["metric"]): r for r in summaries
                  if r["task"] == task and r["group"] == group and r["model"] == "ALL_AVAILABLE"}
            if columns[0] not in rr or columns[1] not in rr:
                continue
            lines.append(f"| {task} | {group} | " + " | ".join(fmt(rr[c]) for c in columns) + " |")
    lines += ["", "## Same-answer selected subset (equal model then language means)", "",
              "Rows where both prompts give the same answer.", "",
              "| Task | Group | Paired ECE penalty | Same-answer ECE penalty [95% CI] |",
              "|---|---|---:|---:|"]
    for task in TASK_OPTIONS:
        for group in ("English", "African"):
            rr = {r["population"]: r for r in summaries if r["task"] == task and r["group"] == group
                  and r["model"] == "ALL_AVAILABLE" and r["metric"] == "vb_minus_tp_adaptive_ece"}
            if "same_answer_selected" in rr:
                lines.append(f"| {task} | {group} | {fmt(rr['paired_parseable'])} | "
                             f"{fmt(rr['same_answer_selected'])} |")
    lines += ["", "## Output files", "",
              "`cell_metrics.csv`: paired protocol metrics, same-answer sensitivity, and raw "
              "total/parseable accuracy with intervals.",
              "`arm_metrics.csv`: each prompt on its own parseable rows, including token-only "
              "models.",
              "`group_metrics.csv`: equal-language/equal-model summaries and pooled linear rates.",
              "`paired_counts.csv` and `raw_counts.csv`: denominators, pairing losses, and raw "
              "coverage.",
              "`provenance.json`: settings, inputs and rosters.", ""]
    (out / "report.md").write_text("\n".join(lines))


def plot_results(out, cells, groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.5))
    colors = {"English": "#0072B2", "African": "#D55E00"}
    for i, group in enumerate(("English", "African")):
        selected = [r for r in cells if r["task"] == "afrimmlu" and r["group"] == group
                    and r["population"] == "paired_parseable"
                    and r["metric"] == "vb_minus_tp_adaptive_ece"]
        rr = {r["metric"]: r for r in groups if r["task"] == "afrimmlu" and r["group"] == group
              and r["model"] == "ALL_AVAILABLE" and r["population"] == "paired_parseable"}
        for j, arm in enumerate(("tp", "vb")):
            x, y = rr[arm + "_accuracy"], rr[arm + "_mean_confidence"]
            axes[0].errorbar(x["estimate"], y["estimate"],
                             xerr=[[max(0, x["estimate"] - x["lo"])],
                                   [max(0, x["hi"] - x["estimate"])]],
                             yerr=[[max(0, y["estimate"] - y["lo"])],
                                   [max(0, y["hi"] - y["estimate"])]],
                             fmt="o" if j == 0 else "^", color=colors[group], capsize=3,
                             label=f"{group}, {'token probability' if j == 0 else 'verbalised'}")
        r = rr["vb_minus_tp_adaptive_ece"]
        axes[1].scatter(np.random.default_rng(0).uniform(i - .1, i + .1, len(selected)),
                        [cell["estimate"] for cell in selected], s=10, alpha=.3,
                        color=colors[group])
        axes[1].errorbar(i, r["estimate"],
                         yerr=[[r["estimate"] - r["lo"]], [r["hi"] - r["estimate"]]],
                         fmt="D", color=colors[group], capsize=5)
        axes[1].text(i + .15, r["estimate"], f"{r['estimate']:+.3f}", va="center")
    axes[0].plot([.2, 1], [.2, 1], "--", color=".7", lw=.8)
    axes[0].set(xlabel="Each prompt's own accuracy", ylabel="Mean confidence",
                xlim=(.25, 1), ylim=(.25, 1))
    axes[0].legend(fontsize=7, loc="lower right")
    axes[1].axhline(0, color=".7", lw=.8)
    axes[1].set(xticks=[0, 1], xticklabels=["English", "African"], xlim=(-.5, 1.8),
                ylabel="Adaptive ECE penalty (VB − TP)")
    fig.suptitle("AfriMMLU · seven models · each prompt evaluated against its own answer",
                 fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"own_answer_prompt_comparison.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--analysis-dir", type=Path, default=Path("results/analysis"))
    ap.add_argument("--raw-dir", type=Path, action="append", default=None,
                    help="Repeatable. JSONL files directly inside each directory are read. "
                         "Defaults to results/ and results/raw_response_2026-09-15/.")
    ap.add_argument("--out-dir", type=Path,
                    default=Path("results/analysis/response/prompt"))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20260915)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_dirs = args.raw_dir or [Path("results"), Path("results/raw_response_2026-09-15")]
    data, inputs = load_data(args.analysis_dir, raw_dirs)
    rows, groups, pairs, arms, raw = analyse(data, args.n_boot, args.seed)
    for name, table in (("cell_metrics", rows), ("group_metrics", groups),
                        ("paired_counts", pairs), ("arm_metrics", arms), ("raw_counts", raw)):
        write_csv(args.out_dir / f"{name}.csv", table)
    rosters = {t: {a: sorted({k[1] for k in d if k[0] == t}) for a, d in data.items()}
               for t in TASK_OPTIONS}
    provenance = {"seed": args.seed, "n_boot": args.n_boot, "inputs": inputs, "rosters": rosters}
    (args.out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (args.out_dir / "summary.json").write_text(json.dumps(clean_json(groups), indent=2) + "\n")
    make_report(args.out_dir, groups, args.n_boot, args.seed)
    plot_results(args.out_dir, rows, groups)
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
