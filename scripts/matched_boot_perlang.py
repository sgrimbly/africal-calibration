#!/usr/bin/env python3
"""Per-language matched-difficulty contrasts on AfriMMLU (10-model roster).

For each African language L, runs matched_accuracy_bootstrap on the {eng, L} rows, so
English is degraded to L's accuracy with all ten models pooled. Sections are written under
'## ===== lang=L =====' headers, the format fig_forest_perlang.py parses.
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import tempfile

from africal.languages import AFRICAN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/analysis/items_lad10_afrimmlu_tp.csv")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default="results/analysis/matched_boot_perlang_afrimmlu_tp.txt")
    args = ap.parse_args()
    langs = sorted(AFRICAN)

    rows_by_lang = {}
    with open(args.csv) as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames
        for r in reader:
            rows_by_lang.setdefault(r["lang"], []).append(r)
    missing = [lang for lang in langs if lang not in rows_by_lang]
    assert not missing and "eng" in rows_by_lang, f"missing languages in {args.csv}: {missing}"

    sections = [
        "# Per-language matched-difficulty contrasts, AfriMMLU token-prob "
        "(10 models pooled per language)\n"
        "# For each language L: English degraded (cross-fit hardest-first) to L's accuracy; "
        f"id-clustered bootstrap n_boot={args.n_boot}.\n"]
    for lang in langs:
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as tmp:
            w = csv.DictWriter(tmp, fieldnames=header)
            w.writeheader()
            w.writerows(rows_by_lang["eng"])
            w.writerows(rows_by_lang[lang])
            tmp_path = tmp.name
        try:
            res = subprocess.run(
                [sys.executable, "-m", "scripts.matched_accuracy_bootstrap", "--csv", tmp_path,
                 "--n-boot", str(args.n_boot), "--task", f"AfriMMLU tp lang={lang}"],
                capture_output=True, text=True, check=True)
        finally:
            os.unlink(tmp_path)
        sections.append(f"\n## ===== lang={lang} =====\n{res.stdout}")
        print(f"  {lang} done", flush=True)

    with open(args.out, "w") as f:
        f.writelines(sections)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
