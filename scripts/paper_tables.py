#!/usr/bin/env python3
"""Descriptive numbers that no other script prints.

Covers the AfriMMLU summary table (tab:main), the Qwen2.5 ladder (tab:ladder) and its
within-family slope, the Belebele and combined accuracy-AUROC fits, the above-chance AUROC
counts in Section 5.1, the descriptive columns of the confidence-signal table (tab:arms), and the
Uhura ARC-Easy gap in Section 5.1.
"""
import csv
from collections import defaultdict

import numpy as np

from africal.metrics import auroc, coverage_to_match_risk, excess_aurc, expected_calibration_error
from scripts.highacc_pooled import load_cells

A = "results/analysis"
CROSS_FAMILY = ["aya-expanse-8b", "Qwen3-8B", "Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct",
                "gemma-2-9b-it"]
ANCHORS = ["Qwen2.5-32B-Instruct-AWQ", "Qwen3-32B-AWQ"]
LADDER = ["Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct",
          "Qwen2.5-14B-Instruct", "Qwen2.5-32B-Instruct-AWQ"]


def load_rows(path):
    """cells[(model, lang)] = (conf, correct) arrays, rows in file order.

    File order matters: excess_aurc and adaptive ECE break confidence ties by position.
    """
    rows = defaultdict(lambda: ([], []))
    with open(path) as f:
        for r in csv.DictReader(f):
            c, y = rows[(r["model"], r["lang"])]
            c.append(float(r["conf"]))
            y.append(int(r["correct"]))
    return {k: (np.array(c, float), np.array(y, float)) for k, (c, y) in rows.items()}


def arrays(byid, ids):
    recs = [r for i in ids for r in byid[i]]
    return np.array([c for c, _ in recs], float), np.array([y for _, y in recs], float)


def ece(c, y):
    return expected_calibration_error(c, y, adaptive=True)


def african_langs(cells, model):
    return sorted(lang for m, lang in cells if m == model and lang != "eng")


def model_summary(cells, model):
    """English metrics and the mean over African languages of the same metrics."""
    c, y = cells[(model, "eng")]
    budget = 1.0 - y.mean()
    eng = [y.mean(), ece(c, y), auroc(c, y), excess_aurc(c, y), coverage_to_match_risk(c, y, budget)]
    per_lang = []
    for lang in african_langs(cells, model):
        c, y = cells[(model, lang)]
        per_lang.append([y.mean(), ece(c, y), auroc(c, y), excess_aurc(c, y),
                         coverage_to_match_risk(c, y, budget)])
    return eng, list(np.mean(per_lang, axis=0))


def cell_points(cells):
    """(accuracy, AUROC, is_english) per model x language cell with at least 30 rows."""
    pts = []
    for (_, lang), (c, y) in cells.items():
        if len(y) >= 30:
            pts.append((y.mean(), auroc(c, y), lang == "eng"))
    return np.array(pts, float)


def fit(pts):
    slope, _ = np.polyfit(pts[:, 0], pts[:, 1], 1)
    return slope, np.corrcoef(pts[:, 0], pts[:, 1])[0, 1]


def above_chance(cells, n_boot=1000, seed=0):
    """African cells whose id-bootstrap 2.5% AUROC quantile exceeds 0.5, out of all African cells."""
    rng = np.random.default_rng(seed)
    count = total = 0
    for key in sorted(k for k in cells if k[1] != "eng"):
        byid = cells[key]
        ids = np.array(sorted(byid))
        vals = []
        for _ in range(n_boot):
            v = auroc(*arrays(byid, rng.choice(ids, len(ids))))
            if not np.isnan(v):
                vals.append(v)
        total += 1
        count += np.percentile(vals, 2.5) > 0.5
    return count, total


def main():
    mmlu = load_rows(f"{A}/items_lad10_afrimmlu_tp.csv")
    print("# Table tab:main (AfriMMLU token probability; African columns are means over languages)")
    print(f"{'model':28} {'group':8} {'acc':>6} {'ECE':>6} {'AUROC':>6} {'exAURC':>6} {'C2MR':>6}")
    for m in CROSS_FAMILY + ANCHORS:
        for group, row in zip(("English", "African"), model_summary(mmlu, m)):
            print(f"{m:28} {group:8} " + " ".join(f"{v:6.3f}" for v in row))

    print("\n# Table tab:ladder (Qwen2.5 on AfriMMLU token probability)")
    for m in LADDER:
        eng, afr = model_summary(mmlu, m)
        print(f"{m:28} acc {eng[0]:.3f} / {afr[0]:.3f}   AUROC {eng[2]:.3f} / {afr[2]:.3f}")
    ladder = cell_points({k: v for k, v in mmlu.items() if k[0] in LADDER})
    print(f"within-family AUROC-accuracy slope over {len(ladder)} cells: {fit(ladder)[0]:+.3f}")

    print("\n# Accuracy-AUROC fits (Section 5.1 and Figure 2)")
    bele = cell_points(load_rows(f"{A}/items_belebele_tp.csv"))
    both = np.vstack([cell_points(mmlu), bele])
    afr = both[both[:, 2] == 0]
    print(f"Belebele: slope {fit(bele)[0]:+.3f}, r = {fit(bele)[1]:.3f} ({len(bele)} cells)")
    print(f"AfriMMLU + Belebele: slope {fit(both)[0]:+.3f}, r = {fit(both)[1]:.3f} ({len(both)} cells); "
          f"African cells only r = {fit(afr)[1]:.3f}")

    print("\n# Above-chance AUROC (seven models; id bootstrap, B=1000, seed 0)")
    for task in ("afrimmlu", "afrixnli"):
        count, total = above_chance(load_cells(f"{A}/items_cap7_{task}_tp.csv"))
        print(f"{task}: {count} of {total} African cells")

    print("\n# Table tab:arms, descriptive columns (five cross-family models; AfriMMLU)")
    for arm, path in (("token probability", "items_cap7_afrimmlu_tp"),
                      ("verbalised", "items_cap7_afrimmlu_verb"),
                      ("self-consistency", "items_sc_afrimmlu")):
        cells = load_rows(f"{A}/{path}.csv")
        rows = [model_summary(cells, m) for m in CROSS_FAMILY]
        eng = np.mean([r[0] for r in rows], axis=0)
        afr = np.mean([r[1] for r in rows], axis=0)
        print(f"{arm:18} AUROC {eng[2]:.3f} / {afr[2]:.3f}   ECE {eng[1]:.3f} / {afr[1]:.3f}")

    print("\n# Uhura ARC-Easy against AfriMMLU (Section 5.1; five cross-family models, "
          "English / mean over African languages)")
    for name, cells in (("Uhura ARC-Easy", load_rows(f"{A}/items_uhura_arc_tp.csv")),
                        ("AfriMMLU", mmlu)):
        rows = [model_summary(cells, m) for m in CROSS_FAMILY]
        for m, (eng, afr) in zip(CROSS_FAMILY, rows):
            print(f"{name:15} {m:24} acc {eng[0]:.3f} / {afr[0]:.3f}   AUROC {eng[2]:.3f} / {afr[2]:.3f}")
        eng = np.mean([r[0] for r in rows], axis=0)
        afr = np.mean([r[1] for r in rows], axis=0)
        print(f"{name:15} {'mean':24} acc {eng[0]:.3f} / {afr[0]:.3f}   AUROC {eng[2]:.3f} / {afr[2]:.3f}"
              f"   AUROC gap {afr[2] - eng[2]:+.3f}")


if __name__ == "__main__":
    main()
