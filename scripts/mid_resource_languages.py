#!/usr/bin/env python3
"""Residuals of non-African mid-resource languages from the per-cell AUROC ~ accuracy line.

Fits the per-cell line on the Global-MMLU English + African cells (items_global_mmlu_tp.csv)
and reports the residuals of the six mid-tier languages fr, hi, vi, tr, id, bn
(items_gmmid_tp.csv) against it. Writes results/analysis/mid_resource_languages.txt.
"""
from __future__ import annotations

import csv
from collections import defaultdict

import numpy as np

from africal.metrics import auroc, expected_calibration_error

MID = ["fr", "hi", "vi", "tr", "id", "bn"]


def cells(path, langs=None):
    d = defaultdict(lambda: ([], []))
    with open(path) as f:
        for r in csv.DictReader(f):
            if langs and r["lang"] not in langs:
                continue
            c, y = d[(r["model"], r["lang"])]
            c.append(float(r["conf"]))
            y.append(int(r["correct"]))
    out = {}
    for k, (c, y) in d.items():
        c, y = np.asarray(c, float), np.asarray(y, int)
        if len(y) < 100 or len(set(y)) < 2:
            continue
        out[k] = (y.mean(), auroc(c, y), expected_calibration_error(c, y, adaptive=True))
    return out


def main():
    base = cells("results/analysis/items_global_mmlu_tp.csv")
    mid = cells("results/analysis/items_gmmid_tp.csv", langs=set(MID))

    bx = np.array([v[0] for v in base.values()])
    ba = np.array([v[1] for v in base.values()])
    slope, icept = np.polyfit(bx, ba, 1)
    r = np.corrcoef(bx, ba)[0, 1]
    base_sd = float(np.std(ba - (icept + slope * bx)))

    lines = [
        "# Mid-tier languages against the AUROC ~ accuracy line fitted on English and African",
        "# Global-MMLU cells (token probability).",
        f"line fit on {len(base)} eng+African cells: AUROC = {icept:.3f} + {slope:.3f}*acc  "
        f"(r={r:.2f}); in-sample residual sd={base_sd:.3f}", ""]

    res = []
    for lang in MID:
        rows = {k: v for k, v in mid.items() if k[1] == lang}
        rr = [au - (icept + slope * acc) for acc, au, _ in rows.values()]
        res.extend(rr)
        accs = [v[0] for v in rows.values()]
        lines.append(f"  {lang}: {len(rows)} cells  acc {min(accs):.2f}-{max(accs):.2f}  "
                     f"mean resid {np.mean(rr):+.3f}")
    lines.append(f"\n{len(res)} mid-tier cells: residual mean={np.mean(res):+.3f}  "
                 f"sd={np.std(res):.3f}  max|resid|={max(abs(x) for x in res):.3f}  "
                 f"(vs in-sample sd {base_sd:.3f})")

    out = "results/analysis/mid_resource_languages.txt"
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
