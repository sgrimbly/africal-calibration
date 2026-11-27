#!/usr/bin/env python3
"""Pooled CI and accuracy-cutoff sweep for the high-accuracy matched contrast (App. C(iv)).

For each cutoff, pools the African Belebele cells at or above it and bootstraps the mean
dAUROC and dECE against the same models' degraded English. Each replicate draws one shared
set of question ids and re-runs every cell's degradation on it.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict

import numpy as np

from africal.languages import TIER
from africal.metrics import auroc
from scripts.matched_accuracy_bootstrap import pool
from scripts.matched_robustness import degrade_hardest, ece, sep


B = 2000
DATA_PATH = "results/analysis/items_belebele_tp.csv"
OUT_PATH = "results/analysis/highacc_pooled.txt"


def load_cells(path):
    """cells[(model, lang)][id] = list of (conf, correct)."""
    cells = defaultdict(lambda: defaultdict(list))
    with open(path) as f:
        for r in csv.DictReader(f):
            cells[(r["model"], r["lang"])][int(r["id"])].append(
                (float(r["conf"]), int(r["correct"]))
            )
    return cells


def crossfit_difficulty(cells, model):
    """d[id] = mean English correctness of OTHER models (lower = harder)."""
    diff = defaultdict(list)
    for (m2, l2), byid in cells.items():
        if l2 != "eng" or m2 == model:
            continue
        for i, recs in byid.items():
            diff[i].extend(c for _, c in recs)
    return {i: float(np.mean(v)) for i, v in diff.items()}


def matched_cell(eng_byid, afr_byid, difficulty, ids):
    ac, ay = pool(afr_byid, ids)
    if ay.size == 0 or ay.min() == ay.max():
        return None
    a_star = float(ay.mean())
    ec, ey = degrade_hardest(eng_byid, ids, difficulty, a_star)
    if ey.size == 0 or ey.min() == ey.max():
        return None
    return dict(a_star=a_star, eng_deg=float(ey.mean()), dsep=sep(ac, ay) - sep(ec, ey),
                dAUROC=auroc(ac, ay) - auroc(ec, ey), dECE=ece(ac, ay) - ece(ec, ey))


def pooled_boot(cells, qualifying, rng, n_boot=B):
    """Pooled bootstrap over `qualifying` [(accuracy, model, lang)] with one shared id draw.

    Returns (point_au, point_ec, boot_au, boot_ec): point estimates on all ids and the
    per-replicate means across cells.
    """
    pt_au, pt_ec = [], []
    cell_data = []
    for (_, m, lang) in qualifying:
        eng_byid = cells[(m, "eng")]
        afr_byid = cells[(m, lang)]
        diff = crossfit_difficulty(cells, m)
        ids = sorted(set(eng_byid) & set(afr_byid))
        r = matched_cell(eng_byid, afr_byid, diff, ids)
        if r:
            pt_au.append(r["dAUROC"])
            pt_ec.append(r["dECE"])
        cell_data.append((m, lang, eng_byid, afr_byid, diff))

    point_au = float(np.mean(pt_au))
    point_ec = float(np.mean(pt_ec))

    # Ids present in every qualifying cell, for both English and African.
    common = None
    for (m, lang, eng_byid, afr_byid, diff) in cell_data:
        ids_m = set(eng_byid) & set(afr_byid)
        common = ids_m if common is None else (common & ids_m)
    common = np.array(sorted(common))
    n = len(common)

    boot_au, boot_ec = [], []
    for _ in range(n_boot):
        draw = list(common[rng.integers(0, n, n)])
        au_r, ec_r = [], []
        for (m, lang, eng_byid, afr_byid, diff) in cell_data:
            r = matched_cell(eng_byid, afr_byid, diff, draw)
            if r is not None:
                au_r.append(r["dAUROC"])
                ec_r.append(r["dECE"])
        if au_r:
            boot_au.append(float(np.mean(au_r)))
            boot_ec.append(float(np.mean(ec_r)))

    return point_au, point_ec, np.asarray(boot_au), np.asarray(boot_ec)


def qualifying_cells(cells, cutoff, models=None):
    """African cells with accuracy >= cutoff, as (accuracy, model, lang), highest first."""
    hi = []
    for (m, lang), byid in cells.items():
        if models and m not in models:
            continue
        if lang == "eng" or TIER.get(lang, -1) not in (0, 1, 2):
            continue
        a = float(np.mean([c for recs in byid.values() for _, c in recs]))
        if a >= cutoff:
            hi.append((a, m, lang))
    hi.sort(reverse=True)
    return hi


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default=DATA_PATH)
    ap.add_argument("--models", default="", help="comma-separated model subset; default keeps all models")
    ap.add_argument("--cutoffs", default="0.50,0.55,0.60,0.65")
    ap.add_argument("--n-boot", type=int, default=B)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default=OUT_PATH)
    args = ap.parse_args()

    cells = load_cells(args.csv)
    models = {m for m in args.models.split(",") if m}
    cutoffs = [float(v) for v in args.cutoffs.split(",") if v]

    lines = [
        "# High-accuracy matched contrast, pooled bootstrap",
        f"dataset={args.label or args.csv}",
        f"models={sorted(models) if models else 'all'}",
        f"difficulty donors={sorted({m for m, lang in cells if lang == 'eng'})}",
        f"B={args.n_boot}; id-clustered shared draw",
        "",
    ]

    sweep = []
    for k, cutoff in enumerate(cutoffs):
        qualifying = qualifying_cells(cells, cutoff, models)
        lines.append(f"## Cutoff >= {cutoff:.2f}: {len(qualifying)} qualifying cells")
        for a, m, lang in qualifying:
            lines.append(f"  {m}/{lang}  accuracy={a:.3f}")
        if not qualifying:
            lines.append("  no qualifying cells")
            lines.append("")
            sweep.append((cutoff, 0, None, None, None, None))
            continue

        point_au, point_ec, boot_au, boot_ec = pooled_boot(
            cells, qualifying, np.random.default_rng(args.seed + k), args.n_boot
        )
        au90 = np.quantile(boot_au, [0.05, 0.95])
        au95 = np.quantile(boot_au, [0.025, 0.975])
        ec90 = np.quantile(boot_ec, [0.05, 0.95])
        ec95 = np.quantile(boot_ec, [0.025, 0.975])
        lines.append(
            f"  dAUROC={point_au:+.3f}; 90% [{au90[0]:+.3f},{au90[1]:+.3f}]; "
            f"95% [{au95[0]:+.3f},{au95[1]:+.3f}]"
        )
        lines.append(
            f"  dECE={point_ec:+.3f}; 90% [{ec90[0]:+.3f},{ec90[1]:+.3f}]; "
            f"95% [{ec95[0]:+.3f},{ec95[1]:+.3f}]"
        )
        lines.append(f"  valid bootstrap replicates={len(boot_au)}/{args.n_boot}")
        lines.append("")
        sweep.append((cutoff, len(qualifying), point_au, au95, point_ec, ec95))

    lines.append("## 95% intervals by cutoff")
    for cutoff, count, point_au, au95, point_ec, ec95 in sweep:
        if count == 0:
            lines.append(f"  {cutoff:.2f}  n=0")
        else:
            lines.append(
                f"  {cutoff:.2f}  n={count}  dAUROC={point_au:+.3f} "
                f"[{au95[0]:+.3f},{au95[1]:+.3f}]  dECE={point_ec:+.3f} "
                f"[{ec95[0]:+.3f},{ec95[1]:+.3f}]"
            )

    output = "\n".join(lines) + "\n"
    with open(args.out, "w") as f:
        f.write(output)
    print(output, end="")


if __name__ == "__main__":
    main()
