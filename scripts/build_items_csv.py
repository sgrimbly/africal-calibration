#!/usr/bin/env python3
"""Build an item-level CSV (model,lang,id,rotation,conf,correct) from run_vllm result JSONL.

One row per parsed (model, lang, id, rotation); unparsed rows (pred, confidence or correct is
None) are dropped, not imputed. Model names are written as HF basenames. Optional filters:
--meta KEY=VALUE, --langs, --models.

  python -m scripts.build_items_csv --glob 'results/*-global_mmlu-*-token_prob-en.jsonl' \
      --meta cultural_sensitivity_label=CA --out results/analysis/items_global_mmlu_ca_tp.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys


def _basename(model: str) -> str:
    return model.rsplit("/", 1)[-1]


def iter_rows(glob_pat, meta_filter=None, langs=None, models=None):
    """Yield (model_basename, lang, id, rotation, conf, correct) for each parsed, unfiltered row."""
    mkey, mval = (meta_filter.split("=", 1) if meta_filter else (None, None))
    lang_set = set(langs) if langs else None
    model_set = set(models) if models else None
    for path in sorted(glob.glob(glob_pat)):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("pred") is None or r.get("correct") is None or r.get("confidence") is None:
                    continue
                m = _basename(r["model"])
                lang = r["lang"]
                if lang_set is not None and lang not in lang_set:
                    continue
                if model_set is not None and m not in model_set:
                    continue
                if mkey is not None:
                    meta = r.get("meta") or {}
                    if str(meta.get(mkey)) != mval:
                        continue
                yield (m, lang, r["id"], r["rotation"], r["confidence"], r["correct"])


def build(glob_pat, out_path, meta_filter=None, langs=None, models=None):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    n_files = len(glob.glob(glob_pat))
    if n_files == 0:
        print(f"WARNING: no files match {glob_pat!r} -- nothing written", file=sys.stderr)
        return 0
    n = 0
    seen_models, seen_langs = set(), set()
    with open(out_path, "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["model", "lang", "id", "rotation", "conf", "correct"])
        for (m, lang, _id, rot, conf, correct) in iter_rows(glob_pat, meta_filter, langs, models):
            w.writerow([m, lang, _id, rot, conf, correct])
            n += 1
            seen_models.add(m)
            seen_langs.add(lang)
    print(f"{out_path}: {n} parsed rows from {n_files} files "
          f"({len(seen_models)} models, {len(seen_langs)} langs)"
          + (f"  [meta {meta_filter}]" if meta_filter else ""))
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--glob", required=True, help="glob over result JSONL files")
    ap.add_argument("--out", required=True, help="output CSV path")
    ap.add_argument("--meta", default=None, help="keep rows where meta[KEY]==VALUE (KEY=VALUE)")
    ap.add_argument("--langs", default=None, help="comma-separated language allowlist")
    ap.add_argument("--models", default=None, help="comma-separated model-basename allowlist")
    args = ap.parse_args()
    langs = args.langs.split(",") if args.langs else None
    models = args.models.split(",") if args.models else None
    build(args.glob, args.out, meta_filter=args.meta, langs=langs, models=models)


if __name__ == "__main__":
    main()
