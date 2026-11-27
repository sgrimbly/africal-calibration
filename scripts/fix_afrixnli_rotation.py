#!/usr/bin/env python3
"""Drop the duplicated rotation-3 rows from the AfriXNLI item CSVs in results/analysis/.

AfriXNLI has three options, so with options shifted by (i + rot) % 3, rotation 3 repeats the
order of rotation 0 and would count that answer position twice. Idempotent.
"""
from __future__ import annotations

import csv
import glob
import os

DIR = "results/analysis"


def main():
    for path in sorted(glob.glob(f"{DIR}/items_*afrixnli*.csv")):
        with open(path) as f:
            rows = list(csv.DictReader(f))
            fields = rows[0].keys() if rows else []
        dropped = [r for r in rows if r["rotation"] == "3"]
        if not dropped:
            print(f"  {os.path.basename(path)}: no rotation-3 rows, skipped")
            continue
        kept = [r for r in rows if r["rotation"] != "3"]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(fields))
            w.writeheader()
            w.writerows(kept)
        print(f"  {os.path.basename(path)}: dropped {len(dropped)} rotation-3 rows, "
              f"kept {len(kept)}")


if __name__ == "__main__":
    main()
