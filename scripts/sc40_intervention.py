#!/usr/bin/env python3
"""Compare African discrimination under self-consistency with n=40 and n=10 samples.

For the three models with both runs, compares token-prob, SC n=10 and SC n=40 confidence on
pooled African AfriMMLU cells (AUROC, excess AURC, C2MR at the model's own English risk).
The n=40 - n=10 difference gets a paired bootstrap over question ids (the same ids drawn for
both signals). Writes results/analysis/sc40_intervention.txt.
"""
from __future__ import annotations

import csv
from collections import defaultdict

import numpy as np

from africal.metrics import auroc, coverage_to_match_risk, excess_aurc
from africal.languages import AFRICAN

MODELS = ["Qwen2.5-7B-Instruct", "gemma-2-9b-it", "aya-expanse-8b"]
SIGNALS = [("token_prob", "results/analysis/items_lad10_afrimmlu_tp.csv"),
           ("sc_n10", "results/analysis/items_sc_afrimmlu.csv"),
           ("sc_n40", "results/analysis/items_sc40_afrimmlu.csv")]
N_BOOT, SEED = 1000, 0


def load(path):
    """d[model][{'eng','afr'}][id] = list of (conf, correct)."""
    d = defaultdict(lambda: {"eng": defaultdict(list), "afr": defaultdict(list)})
    with open(path) as f:
        for r in csv.DictReader(f):
            m = r["model"]
            if m not in MODELS:
                continue
            grp = "eng" if r["lang"] == "eng" else ("afr" if r["lang"] in AFRICAN else None)
            if grp:
                d[m][grp][int(r["id"])].append((float(r["conf"]), int(r["correct"])))
    return d


def flat(by_id, ids):
    c, y = [], []
    for i in ids:
        for cf, corr in by_id.get(i, ()):
            c.append(cf)
            y.append(corr)
    return np.asarray(c, float), np.asarray(y, float)


def stats(d, m, eng_ids=None, afr_ids=None):
    ce, ye = flat(d[m]["eng"], eng_ids if eng_ids is not None else d[m]["eng"].keys())
    ca, ya = flat(d[m]["afr"], afr_ids if afr_ids is not None else d[m]["afr"].keys())
    eng_risk = 1.0 - ye.mean()
    return {"auroc_afr": auroc(ca, ya), "auroc_eng": auroc(ce, ye),
            "eaurc_afr": excess_aurc(ca, ya), "acc_afr": ya.mean(), "acc_eng": ye.mean(),
            "c2mr": coverage_to_match_risk(ca, ya, eng_risk)}


def main():
    data = {name: load(path) for name, path in SIGNALS}
    lines = [f"# Self-consistency sample count: token-prob vs SC n=10 vs SC n=40, "
             f"{len(MODELS)} models, African cells pooled per model\n"
             f"# C2MR = coverage at the model's own English full-coverage risk. "
             f"Paired id-clustered bootstrap (B={N_BOOT}) on the n=40 - n=10 contrast.\n"]

    for m in MODELS:
        lines.append(f"\n## {m}")
        for name, _ in SIGNALS:
            if m not in data[name]:
                lines.append(f"  {name:<10} missing")
                continue
            s = stats(data[name], m)
            lines.append(
                f"  {name:<10} accAfr={s['acc_afr']:.3f}  AUROCafr={s['auroc_afr']:.3f}  "
                f"AUROCeng={s['auroc_eng']:.3f}  eAURCafr={s['eaurc_afr']:.3f}  "
                f"C2MR={s['c2mr']:.3f}")

        # Paired bootstrap of sc40 - sc10 over the ids both runs share.
        d10, d40 = data["sc_n10"][m], data["sc_n40"][m]
        eng_ids = sorted(set(d10["eng"]) & set(d40["eng"]))
        afr_ids = sorted(set(d10["afr"]) & set(d40["afr"]))
        rng = np.random.default_rng(SEED)
        deltas = {"auroc_afr": [], "eaurc_afr": [], "c2mr": []}
        for _ in range(N_BOOT):
            eb = list(rng.choice(eng_ids, len(eng_ids), replace=True))
            ab = list(rng.choice(afr_ids, len(afr_ids), replace=True))
            s10 = stats(data["sc_n10"], m, eb, ab)
            s40 = stats(data["sc_n40"], m, eb, ab)
            for k in deltas:
                deltas[k].append(s40[k] - s10[k])
        for k, v in deltas.items():
            v = np.asarray(v)
            lo, hi = np.percentile(v, [2.5, 97.5])
            lines.append(f"  d(n40-n10) {k:<10} {v.mean():+.3f} [{lo:+.3f},{hi:+.3f}]")

    out = "results/analysis/sc40_intervention.txt"
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
