#!/usr/bin/env python3
"""Per-subject English vs African accuracy, AUROC and ECE on AfriMMLU.

Item index maps to the same subject in every language, and the elementary_mathematics
options are numeric and language-invariant, so maths acts as a control where knowledge is
held fixed across languages. Reports per-model, per-subject gaps, the AUROC ~ accuracy slope
across subjects, and the maths vs other-subject accuracy and AUROC gaps.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict

import numpy as np

from africal.metrics import auroc, expected_calibration_error
from africal.languages import TIER

MATHS = "elementary_mathematics"


def ece(c, y):
    return expected_calibration_error(np.asarray(c, float), np.asarray(y, float), adaptive=True)


def load_subjects(path):
    with open(path) as f:
        return {int(r["id"]): r["subject"] for r in csv.DictReader(f)}


def load(path, subj):
    """rows[model][subject]['eng'|'afr'] = [(conf, correct), ...]."""
    rows = defaultdict(lambda: defaultdict(lambda: {"eng": [], "afr": []}))
    with open(path) as f:
        for r in csv.DictReader(f):
            s = subj.get(int(r["id"]))
            if s is None:
                continue
            rec = (float(r["conf"]), int(r["correct"]))
            lang = r["lang"]
            if lang == "eng":
                rows[r["model"]][s]["eng"].append(rec)
            elif TIER.get(lang, -1) in (0, 1, 2):
                rows[r["model"]][s]["afr"].append(rec)
    return rows


def stats(recs):
    c = [x for x, _ in recs]
    y = [b for _, b in recs]
    return float(np.mean(y)), auroc(c, y), ece(c, y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/analysis/items_lad10_afrimmlu_tp.csv")
    ap.add_argument("--subjects", default="results/analysis/afrimmlu_id_subject.csv")
    args = ap.parse_args()
    subj = load_subjects(args.subjects)
    rows = load(args.csv, subj)
    models = sorted(rows)
    subjects = sorted({s for m in rows for s in rows[m]})

    print(f"# per-subject decoupling  ({args.csv})")
    print("# acc/AUROC/ECE: English vs African(pooled); gaps = English - African")
    pts_acc, pts_auroc = [], []
    maths_accgap, know_accgap = [], []
    maths_aurocgap, know_aurocgap = [], []
    for m in models:
        print(f"\n## {m}")
        print(f"  {'subject':26} {'engAcc':>6} {'afrAcc':>6} {'dAcc':>6} | "
              f"{'engAU':>6} {'afrAU':>6} {'dAU':>6} | {'engECE':>6} {'afrECE':>6}")
        for s in subjects:
            e, a = rows[m][s]["eng"], rows[m][s]["afr"]
            if not e or not a:
                continue
            ea, eau, eec = stats(e)
            aa, aau, aec = stats(a)
            dacc, dau = ea - aa, eau - aau
            pts_acc.append(aa)
            pts_auroc.append(aau)
            pts_acc.append(ea)
            pts_auroc.append(eau)
            (maths_accgap if s == MATHS else know_accgap).append(dacc)
            (maths_aurocgap if s == MATHS else know_aurocgap).append(dau)
            tag = "  <- maths (language-invariant options)" if s == MATHS else ""
            print(f"  {s:26} {ea:6.3f} {aa:6.3f} {dacc:+6.3f} | "
                  f"{eau:6.3f} {aau:6.3f} {dau:+6.3f} | {eec:6.3f} {aec:6.3f}{tag}")

    # AUROC ~ accuracy across (model, subject, English/African) points.
    pa, pu = np.array(pts_acc), np.array(pts_auroc)
    r = np.corrcoef(pa, pu)[0, 1]
    slope = np.polyfit(pa, pu, 1)[0]
    print(f"\n## AUROC ~ accuracy across subjects: "
          f"slope={slope:+.2f}  r={r:.2f}  (n={len(pa)} points)")
    print(f"## Maths vs knowledge accuracy gap (English-African): "
          f"maths {np.mean(maths_accgap):+.3f} vs knowledge {np.mean(know_accgap):+.3f}")
    print(f"## Maths vs knowledge AUROC gap:                       "
          f"maths {np.mean(maths_aurocgap):+.3f} vs knowledge {np.mean(know_aurocgap):+.3f}")


if __name__ == "__main__":
    main()
