#!/usr/bin/env python3
"""Tokenization premium per language and its correlation with AfriMMLU accuracy.

AfriMMLU is parallel, so the premium is the total token count for the same items (question +
options) relative to English (Petrov et al., 2023; Ahia et al., 2023). Writes
results/analysis/fertility_<label>.csv (read by the resource figure) and prints correlations
with accuracy and CC-100 size. Gated tokenizers (Llama, Gemma, Aya) need HF credentials.

    python -m scripts.tokenizer_fertility --tok Qwen/Qwen2.5-7B-Instruct --label qwen25
"""
from __future__ import annotations

import argparse
import ast
import csv
from collections import defaultdict

import numpy as np

from africal.languages import LANGS


# CC-100 size in MB (data.statmt.org/cc-100); None = language not in CC-100.
CC100_MB = {"eng": 82000.0, "swa": 332.0, "hau": 61.0, "yor": 1.1, "amh": 133.0,
            "zul": 4.3, "xho": 25.0, "ibo": 6.6, "lug": 7.3, "lin": 2.3,
            "wol": 3.6, "orm": 11.0, "sna": None, "kin": None, "sot": None, "ewe": None}


def item_text(row):
    opts = row.get("choices")
    if isinstance(opts, str):
        try:
            opts = ast.literal_eval(opts)
        except (ValueError, SyntaxError):
            opts = [opts]
    return row["question"] + " " + " ".join(map(str, opts or []))


def mean_acc_by_lang(path):
    agg = defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            agg[r["lang"]].append(int(r["correct"]))
    return {lang: float(np.mean(v)) for lang, v in agg.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--acc-csv", default="results/analysis/items_lad10_afrimmlu_tp.csv")
    ap.add_argument("--label", default="qwen25")
    args = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tok)

    toks = {}
    for lang in LANGS:
        ds = load_dataset("masakhane/afrimmlu", lang, split="test")
        total = sum(len(tok.encode(item_text(ds[i]), add_special_tokens=False))
                    for i in range(len(ds)))
        toks[lang] = total
    base = toks["eng"]
    acc = mean_acc_by_lang(args.acc_csv)

    out = f"results/analysis/fertility_{args.label}.csv"
    rows = []
    for lang in LANGS:
        rows.append({"lang": lang, "tokens": toks[lang],
                     "premium": toks[lang] / base,
                     "acc": acc.get(lang, float("nan")),
                     "cc100_mb": CC100_MB.get(lang)})
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["lang", "tokens", "premium", "acc", "cc100_mb"])
        w.writeheader()
        w.writerows(rows)

    print(f"# tokenization premium ({args.tok})")
    print(f"  {'lang':5} {'tokens':>7} {'premium':>8} {'acc':>6} {'cc100MB':>9}")
    for r in sorted(rows, key=lambda r: -r["premium"]):
        cc = "absent" if r["cc100_mb"] is None else f"{r['cc100_mb']:.1f}"
        print(f"  {r['lang']:5} {r['tokens']:7d} {r['premium']:8.2f} {r['acc']:6.3f} {cc:>9}")

    afr = [r for r in rows if r["lang"] != "eng" and not np.isnan(r["acc"])]
    prem = np.log([r["premium"] for r in afr])
    accs = np.array([r["acc"] for r in afr])
    r_prem = float(np.corrcoef(prem, accs)[0, 1])
    print(f"\n  African: corr(acc, log premium) = {r_prem:+.2f}  (n={len(afr)})")
    cc_afr = [r for r in afr if r["cc100_mb"]]
    if cc_afr:
        lc = np.log([r["cc100_mb"] for r in cc_afr])
        ac = np.array([r["acc"] for r in cc_afr])
        lp = np.log([r["premium"] for r in cc_afr])
        r_cc = float(np.corrcoef(lc, ac)[0, 1])
        # partial correlation of accuracy and premium given CC-100: residualise both on log CC-100
        def resid(y, x):
            b, a = np.polyfit(x, y, 1)
            return y - (a + b * x)
        pr = float(np.corrcoef(resid(ac, lc), resid(lp, lc))[0, 1])
        print(f"  African: corr(acc, log CC-100) = {r_cc:+.2f}   "
              f"partial corr(acc, log premium | CC-100) = {pr:+.2f}  (n={len(cc_afr)})")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
