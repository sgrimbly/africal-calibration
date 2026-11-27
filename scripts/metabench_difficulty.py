#!/usr/bin/env python3
"""English item difficulty for AfriMMLU from metabench item-response data.

Maps each AfriMMLU English item to its MMLU test item by question and option text, takes
the error rate over Open LLM Leaderboard v1 models (all, and without the Qwen family) as
difficulty, and reports its Spearman agreement with the cross-fitted Rasch difficulty from the
ten models. Data: metabench (Kipnis et al., ICLR 2025; Zenodo record 12819251, CC BY 4.0).

    python -m scripts.metabench_difficulty --metabench-dir <metabench>/benchmark-data
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from scripts.design_stress_tests import normalise_text, parse_choices

SEED = 20261106
N_BOOT = 2000
SUBJECTS = ("elementary_mathematics", "global_facts", "high_school_geography",
            "high_school_microeconomics", "international_law")

# Qwen family by model name. "qwen" anywhere in the name, plus leaderboard-v1 models
# whose names do not say Qwen but which are, to my knowledge, built on Qwen weights:
# Sailor (Qwen1.5), CausalLM 7B/14B/72B, the Qwen-72B derivatives (names with 72B,
# MoMo-70B, MultiVerse_70B, Smaug-2), and the Qwen1.5-1.8B fine-tunes listed. This is a
# heuristic, not a lineage audit; the "strict" rule (name contains "qwen") is reported
# alongside it.
QWEN_PATTERN = re.compile(
    r"qwen|qwixtral|sail/sailor|causallm/(7b|72b)|causallm-platypus-14b|72b|momo-70b|"
    r"multiverse_70b|smaug-2-72b|reyna-mini-1\.8b|cypher-(laser-)?(mini|mixtral)|"
    r"hercules-mini-1\.8b|tau-1\.8b|nusantara-1\.8b|quan-1\.8b", re.I)

# Names that would indicate one of our ten target models or a close fine-tune.
TARGET_PATTERNS = {
    "Qwen2.5": r"qwen2\.5|qwen2_5", "Qwen3": r"qwen3", "Llama-3.1": r"llama-?3\.1",
    "gemma-2": r"gemma-?2(?!b)", "aya-expanse": r"aya-expanse",
}
# Earlier releases of the same families, reported for context.
ANCESTOR_PATTERNS = {
    "Qwen (1, 1.5, 2)": r"qwen", "Llama-3 (8B/70B)": r"llama-?3(?![.\d])", "gemma (1)": r"gemma",
    "aya-23": r"aya-23",
}


def is_qwen(name, strict=False):
    return "qwen" in name.lower() if strict else bool(QWEN_PATTERN.search(name))


def parse_target_question(prompt):
    """(question, [A, B, C, D]) of the final question in a 5-shot MMLU prompt."""
    shots = list(re.finditer(r"\nAnswer: [ABCD]\n\n", prompt))
    block = prompt[shots[-1].end():] if shots else prompt.split("\n\n", 1)[-1]
    m = re.fullmatch(r"(.*)\nA\. (.*)\nB\. (.*)\nC\. (.*)\nD\. (.*)\nAnswer:\s*", block, re.S)
    if m is None:
        raise ValueError(f"Unparseable prompt block: {block[:120]!r}")
    return m.group(1).strip(), [m.group(k).strip() for k in range(2, 6)]


def _key(question, options):
    return normalise_text(question), tuple(normalise_text(o) for o in options)


def map_items(afri_items, mmlu_by_subject):
    """afri_items: dicts with id, subject, question, choices. mmlu_by_subject: subject ->
    list of (question, options) in test-split order. Returns one record per AfriMMLU item
    with the 0-based MMLU test index, or None when there is not exactly one match."""
    index = defaultdict(list)
    for s, recs in mmlu_by_subject.items():
        for k, (q, opts) in enumerate(recs):
            index[(s, *_key(q, opts))].append(k)
    out = []
    for it in afri_items:
        hits = index.get((it["subject"], *_key(it["question"], parse_choices(it["choices"]))), [])
        out.append({"id": it["id"], "subject": it["subject"], "n_matches": len(hits),
                    "mmlu_index": hits[0] if len(hits) == 1 else None})
    return out


def error_rates(responses, keep_model=lambda m: True):
    """responses: {model: {item: correct}}. Returns {item: (error rate, n models)}."""
    tot, n = defaultdict(float), defaultdict(int)
    for m, by_item in responses.items():
        if not keep_model(m):
            continue
        for i, c in by_item.items():
            tot[i] += c
            n[i] += 1
    return {i: (1.0 - tot[i] / n[i], n[i]) for i in tot}


def load_responses(path):
    out = defaultdict(dict)
    with open(path) as f:
        for r in csv.DictReader(f):
            item, c = int(r["item"]), float(r["correct"])
            if c not in (0.0, 1.0):
                raise ValueError(f"{path}: non-binary correct {c}")
            if item in out[r["source"]]:
                raise ValueError(f"{path}: duplicate {r['source']} item {item}")
            out[r["source"]][item] = c
    return out


def load_prompts(path):
    csv.field_size_limit(10 ** 8)
    with open(path) as f:
        return {int(r["item"]): parse_target_question(r["prompt"]) for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--metabench-dir", required=True,
                    help="metabench benchmark-data directory (mmlu_<subject>.csv and "
                         "mmlu_<subject>_prompts.csv)")
    ap.add_argument("--rasch-csv",
                    default="results/analysis/reference_set/afrimmlu_tp/rasch_difficulty.csv")
    ap.add_argument("--out", default="results/analysis/metabench")
    args = ap.parse_args()
    mdir, out = Path(args.metabench_dir).expanduser(), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from datasets import load_dataset
    from africal.run_vllm import load_raw
    raw = load_raw("afrimmlu", "eng")
    afri = [{"id": i, "subject": r["subject"], "question": r["question"],
             "choices": r["choices"]} for i, r in enumerate(raw)]

    summary = {"metabench_files": [], "subjects": {}}
    prompts, responses, cais = {}, {}, {}
    for s in SUBJECTS:
        rp, pp = mdir / f"mmlu_{s}.csv", mdir / f"mmlu_{s}_prompts.csv"
        summary["metabench_files"] += [rp.name, pp.name]
        prompts[s] = load_prompts(pp)
        responses[s] = load_responses(rp)
        cais[s] = [(r["question"], list(r["choices"]))
                   for r in load_dataset("cais/mmlu", s, split="test")]
        # Metabench item numbers do not follow the cais/mmlu test order, so items are
        # matched on text; record that check and whether metabench is a permutation of
        # the cais/mmlu test rows.
        items = sorted(prompts[s])
        agree = sum(_key(*prompts[s][k]) == _key(*cais[s][k - 1]) for k in items
                    if 0 < k <= len(cais[s]))
        cais_pos = {_key(*x): j for j, x in enumerate(cais[s])}
        hit = [cais_pos.get(_key(*prompts[s][k])) for k in items]
        summary["subjects"][s] = {"metabench_items": len(items), "cais_test_rows": len(cais[s]),
                                  "items_equal_to_cais_row_k_minus_1": agree,
                                  "metabench_items_found_in_cais": sum(h is not None for h in hit),
                                  "metabench_is_permutation_of_cais":
                                      sorted(h for h in hit if h is not None) == list(range(len(cais[s]))),
                                  "models": len(responses[s])}

    # AfriMMLU -> cais/mmlu and, independently, AfriMMLU -> metabench (on the parsed
    # prompt text); an item counts as matched only with exactly one hit.
    to_cais = map_items(afri, cais)
    mb_items = {s: sorted(prompts[s]) for s in SUBJECTS}
    to_mb = map_items(afri, {s: [prompts[s][k] for k in mb_items[s]] for s in SUBJECTS})
    rows = []
    for a, b in zip(to_cais, to_mb):
        rows.append({"id": a["id"], "subject": a["subject"], "cais_matches": a["n_matches"],
                     "metabench_matches": b["n_matches"],
                     "mmlu_test_index": "" if a["mmlu_index"] is None else a["mmlu_index"],
                     "metabench_item": ("" if b["mmlu_index"] is None
                                        else mb_items[a["subject"]][b["mmlu_index"]])})
    with (out / "afrimmlu_metabench_map.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for s in SUBJECTS:
        rs = [r for r in rows if r["subject"] == s]
        summary["subjects"][s].update(afrimmlu_items=len(rs),
                                      matched=sum(r["metabench_item"] != "" for r in rs))

    models = sorted(set().union(*(responses[s] for s in SUBJECTS)))
    summary["n_models_any_subject"] = len(models)
    summary["n_models_all_subjects"] = len(set.intersection(*(set(responses[s]) for s in SUBJECTS)))
    summary["qwen_family_broad"] = sorted(m for m in models if is_qwen(m))
    summary["qwen_family_strict"] = sorted(m for m in models if is_qwen(m, strict=True))
    summary["target_model_hits"] = {k: sorted(m for m in models if re.search(p, m, re.I))
                                    for k, p in TARGET_PATTERNS.items()}
    summary["ancestor_hits"] = {k: len([m for m in models if re.search(p, m, re.I)])
                                for k, p in ANCESTOR_PATTERNS.items()}
    with (out / "metabench_models.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "qwen_broad", "qwen_strict"])
        for m in models:
            w.writerow([m, int(is_qwen(m)), int(is_qwen(m, strict=True))])

    # Difficulty = error rate over the kept models.
    variants = {"all": lambda m: True, "noqwen": lambda m: not is_qwen(m),
                "noqwen_strict": lambda m: not is_qwen(m, strict=True),
                # Without Qwen and without earlier releases of the ten models' families
                # (Llama-3, gemma, aya-23).
                "noladderfamilies": lambda m: not (is_qwen(m) or any(
                    re.search(p, m, re.I) for p in ANCESTOR_PATTERNS.values()))}
    diff = {}
    for name, keep in variants.items():
        er = {s: error_rates(responses[s], keep) for s in SUBJECTS}
        recs = []
        for r in rows:
            if r["metabench_item"] == "":
                continue
            e, n = er[r["subject"]][r["metabench_item"]]
            recs.append({"id": r["id"], "subject": r["subject"],
                         "metabench_item": r["metabench_item"], "difficulty": f"{e:.6f}",
                         "accuracy": f"{1 - e:.6f}", "n_models": n})
        diff[name] = {int(x["id"]): float(x["difficulty"]) for x in recs}
        with (out / f"difficulty_metabench_{name}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(recs[0]))
            w.writeheader()
            w.writerows(recs)
        summary[f"n_models_{name}"] = min(x["n_models"] for x in recs), max(x["n_models"] for x in recs)

    # Agreement with the ten models' cross-fitted Rasch difficulty.
    rasch = defaultdict(list)
    subj_of = {}
    per_target = defaultdict(dict)
    with open(args.rasch_csv) as f:
        for r in csv.DictReader(f):
            rasch[int(r["id"])].append(float(r["rasch_b"]))
            subj_of[int(r["id"])] = r["subject"]
            per_target[r["target_model"]][int(r["id"])] = float(r["rasch_b"])
    mean_b = {i: float(np.mean(v)) for i, v in rasch.items()}
    agree = {}
    for name, d in diff.items():
        ids = sorted(set(d) & set(mean_b))
        res = {"n_ids": len(ids),
               "overall": float(spearmanr([d[i] for i in ids], [mean_b[i] for i in ids])[0])}
        for s in SUBJECTS:
            ss = [i for i in ids if subj_of[i] == s]
            res[s] = float(spearmanr([d[i] for i in ss], [mean_b[i] for i in ss])[0])
        res["per_target_overall"] = {
            m: float(spearmanr([d[i] for i in ids], [b[i] for i in ids])[0])
            for m, b in sorted(per_target.items())}
        # Bootstrap interval over IDs for the overall correlation.
        rng = np.random.default_rng(SEED)
        x, y = np.array([d[i] for i in ids]), np.array([mean_b[i] for i in ids])
        draws = [rng.integers(0, len(ids), len(ids)) for _ in range(N_BOOT)]
        boots = [spearmanr(x[j], y[j])[0] for j in draws]
        res["overall_ci95"] = [float(v) for v in np.quantile(boots, [0.025, 0.975])]
        agree[name] = res
    a, common = diff["all"], sorted(diff["all"])
    summary["spearman_all_vs_variant"] = {
        name: float(spearmanr([a[i] for i in common], [d[i] for i in common])[0])
        for name, d in diff.items() if name != "all"}
    summary["agreement_with_rasch"] = agree
    summary["rasch_csv"] = args.rasch_csv
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("qwen_family_broad", "qwen_family_strict", "metabench_files")},
                     indent=1))


if __name__ == "__main__":
    main()
