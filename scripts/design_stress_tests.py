#!/usr/bin/env python3
"""Stress tests of the hard-tail and difficulty-tilt comparisons against English.

Checks: MMLU-Redux label errors, model-family leakage in the donor difficulty, item
influence, pooling across languages, AUROC within difficulty deciles, and English versus
African-language difficulty. Each bootstrap replicate draws question IDs once and scores
every variant on that draw, so variant differences are paired. Positive Delta AUROC
means higher African discrimination.

    python -m scripts.design_stress_tests
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import multiprocessing as mp
import re
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

from scripts import matched_accuracy_bootstrap as matched
from scripts import reference_set_sensitivity as rss
from scripts.response_subject_support import Selection, WeightedPool

SEED = 20261106
N_DECILES = 10
SCHEMES = ("lomo", "lfo", "lfo_qwen", "lfo_famw")
KEY_ERRORS = ("wrong_groundtruth", "no_correct_answer", "multiple_correct_answers")
REDUX_REPO = "edinburgh-dawg/mmlu-redux-2.0"
OUT = Path("results/analysis/design_stress_tests")
REDUX_MAP = Path("results/analysis/afrimmlu_mmlu_redux_map.csv")  # built from MMLU-Redux if missing
# MMLU-Redux results are also reported for this subject alone.
LABEL_SUBJECT = "global_facts"
# Share of IDs compared in the hardest-items overlap: the hard tail's share of the IDs.
HARDEST_SHARE = 0.37

TASKS = {t: {"path": rss.TASKS[t]["path"], "subject_path": rss.TASKS[t]["subject_path"]}
         for t in ("afrimmlu_tp", "afrixnli_tp")}


def model_family(model, merge_qwen=False):
    name = model.lower()
    if name.startswith("qwen"):
        if merge_qwen:
            return "Qwen"
        return "Qwen2.5" if name.startswith("qwen2.5") else "Qwen3"
    for fam in ("llama", "gemma", "aya"):
        if name.startswith(fam):
            return fam
    return model


def donor_weights(models, target, scheme):
    """{donor: weight} for the cross-fitted difficulty of ``target``."""
    if scheme == "lomo":
        return {m: 1.0 for m in models if m != target}
    merge = scheme == "lfo_qwen"
    fam_t = model_family(target, merge)
    donors = [m for m in models if m != target and model_family(m, merge) != fam_t]
    if scheme in ("lfo", "lfo_qwen"):
        return {m: 1.0 for m in donors}
    if scheme == "lfo_famw":
        size = defaultdict(int)
        for m in donors:
            size[model_family(m)] += 1
        return {m: 1.0 / size[model_family(m)] for m in donors}
    raise ValueError(f"Unknown scheme {scheme}")


def weighted_donor_accuracy(rows, weights, ids, lang="eng"):
    """sum_m w_m k_mi / sum_m w_m n_mi over donors; with unit weights this equals
    matched.crossfit_difficulty (pooled rows of the other models)."""
    out = {}
    for i in ids:
        k = n = 0.0
        for m, w in weights.items():
            recs = rows[m][lang].get(i, ())
            k += w * sum(c for _, c in recs)
            n += w * len(recs)
        out[i] = k / n if n > 0 else float("nan")
    return out


def weighted_rasch_difficulty(rows, weights, ridge=0.01):
    """Rasch b from the donors' English responses, counts scaled by donor weight.
    Unit weights reproduce rss.rasch_crossfit_difficulty exactly."""
    donors = sorted(weights)
    ids = sorted({i for m in donors for i in rows[m]["eng"]})
    pos = {i: j for j, i in enumerate(ids)}
    mi, ii, kk, nn = [], [], [], []
    for a, m in enumerate(donors):
        for i, recs in rows[m]["eng"].items():
            if recs:
                mi.append(a)
                ii.append(pos[i])
                kk.append(weights[m] * sum(c for _, c in recs))
                nn.append(weights[m] * len(recs))
    _, b = rss.fit_rasch(mi, ii, kk, nn, len(donors), len(ids), ridge=ridge)
    return {i: float(b[pos[i]]) for i in ids}


def build_dataset(task, path, subject_path, schemes=SCHEMES):
    rows = matched.load(path)
    by_lang = rss.load_by_language(path)
    models = sorted(rows)
    shared = sorted(set.intersection(*(set(rows[m]["eng"]) & set(rows[m]["afr"]) for m in models)))
    if subject_path:
        with open(subject_path) as f:
            subj_of = {int(r["id"]): r["subject"] for r in csv.DictReader(f)}
        subjects = sorted({subj_of[i] for i in shared})
        subj = np.array([subjects.index(subj_of[i]) for i in shared])
    else:
        subjects, subj = ["all"], np.zeros(len(shared), int)
    groups = {s: np.flatnonzero(subj == k) for k, s in enumerate(subjects)}
    fold_map = matched.make_fold_map(shared, seed=0)
    folds = [fold_map[i] for i in shared]
    langs = sorted({lang for m in models for lang in by_lang[m]})
    per_model = {}
    for m in models:
        eng = WeightedPool(rows[m]["eng"], shared)
        afr = WeightedPool(rows[m]["afr"], shared)
        lang_pools = {lang: WeightedPool(by_lang[m][lang], shared) for lang in langs
                      if any(by_lang[m][lang].get(i) for i in shared)}
        sch = {}
        for scheme in schemes:
            w = donor_weights(models, m, scheme)
            donor = weighted_donor_accuracy(rows, w, shared)
            b = weighted_rasch_difficulty(rows, w)
            diff = np.array([b[i] for i in shared])
            dscore = np.array([donor[i] for i in shared])
            sch[scheme] = {"donors": w, "diff": diff, "diff_z": (diff - diff.mean()) / diff.std(),
                           "donor": dscore, "selector": Selection(eng, afr, dscore, folds),
                           "deciles": rss.assign_quantile_strata(diff, N_DECILES)}
        per_model[m] = {"eng": eng, "afr": afr, "langs": lang_pools, "schemes": sch,
                        "eng_id_acc": eng.id_y / np.maximum(eng.id_n, 1)}
    return {"task": task, "path": path, "models": models, "ids": shared, "subjects": subjects,
            "subj": subj, "groups": groups, "langs": langs, "per_model": per_model,
            "rows": rows, "by_lang": by_lang, "has_subjects": bool(subject_path), "keeps": {}}


def keep_shares(ds, keep):
    subj = ds["subj"][keep]
    return np.array([np.mean(subj == k) for k in range(len(ds["subjects"]))])


def draw(ds, seed):
    """(W, order): identity at seed None, else the subject-stratified ID draw of rss."""
    return rss.draw_weights(ds, None if seed is None else np.random.default_rng(seed))


def pairs_auroc(stats_list):
    """Pair-weighted (stratified Mann-Whitney) AUROC from a list of (auroc, npos, nneg)."""
    num = den = 0.0
    for au, npos, nneg in stats_list:
        p = npos * nneg
        if p > 0 and np.isfinite(au):
            num += au * p
            den += p
    return num / den if den > 0 else float("nan")


def _stats(pool, w):
    s = pool.stats(w)
    n = float(np.dot(np.asarray(w, float), pool.id_n))
    npos = s["accuracy"] * n if n else 0.0
    return s, npos, n - npos


def model_contrasts(ds, m, W, order, scheme="lomo", keep=None, parts=("hardtail",),
                    shares=None):
    obj = ds["per_model"][m]
    sch = obj["schemes"][scheme]
    eng, afr = obj["eng"], obj["afr"]
    if keep is None:
        keep = np.ones(len(ds["ids"]), bool)
    Wk = W * keep
    ordk = order[keep[order]]
    a_full, e_full = afr.stats(Wk), eng.stats(Wk)
    out = {"full|dAUROC": a_full["auroc"] - e_full["auroc"],
           "full|afr_auroc": a_full["auroc"], "full|eng_auroc": e_full["auroc"],
           "full|afr_acc": a_full["accuracy"], "full|eng_acc": e_full["accuracy"]}
    selected, _ = sch["selector"].adaptive(ordk)
    e_ht, a_ht = eng.stats(selected), afr.stats(selected)
    out.update({"hardtail|dAUROC": a_full["auroc"] - e_ht["auroc"],
                "hardtail|dAUROC_paired": a_ht["auroc"] - e_ht["auroc"],
                "hardtail|eng_auroc": e_ht["auroc"], "hardtail|eng_acc": e_ht["accuracy"],
                "hardtail|n_ids": float(np.count_nonzero(selected))})
    if ds["has_subjects"]:
        out[f"hardtail|share_{LABEL_SUBJECT}"] = float(
            selected[ds["subj"] == ds["subjects"].index(LABEL_SUBJECT)].sum() / selected.sum())
    if "tilt" in parts:
        view = {"per_model": {m: {"eng": eng, "diff_z": sch["diff_z"]}}, "subj": ds["subj"],
                "shares": keep_shares(ds, keep) if shares is None else shares}
        r = rss.difficulty_tilted_contrast(view, m, afr, Wk)
        for k in ("dAUROC", "eng_auroc_w", "ess_share", "feasible", "lambda"):
            out[f"tilt|{k}"] = r[k]
    if "curve" in parts:
        for q in rss.QS:
            thr = rss.weighted_quantile_threshold(sch["diff"], Wk, q)
            ws = Wk * (sch["diff"] >= thr)
            e_sel, a_sel = eng.stats(ws), afr.stats(ws)
            out[f"R1|q={q:.1f}|dAUROC"] = a_full["auroc"] - e_sel["auroc"]
            out[f"R1|q={q:.1f}|dAUROC_paired"] = a_sel["auroc"] - e_sel["auroc"]
            out[f"R1|q={q:.1f}|eng_auroc"] = e_sel["auroc"]
    if "langpool" in parts:
        lang_stats = [_stats(pool, Wk) for pool in obj["langs"].values()]
        mean_lang = float(np.nanmean([s["auroc"] for s, _, _ in lang_stats]))
        strat = pairs_auroc([(s["auroc"], p, n) for s, p, n in lang_stats])
        for ref, eau in (("full", e_full["auroc"]), ("hardtail", e_ht["auroc"])):
            out[f"langpool|{ref}|pooled"] = a_full["auroc"] - eau
            out[f"langpool|{ref}|langmean"] = mean_lang - eau
            out[f"langpool|{ref}|langstrat"] = strat - eau
        out["langpool|afr_pooled"] = a_full["auroc"]
        out["langpool|afr_langmean"] = mean_lang
        out["langpool|afr_langstrat"] = strat
    if "covadj" in parts:
        dec = sch["deciles"]
        e_list, a_list, al_list, eq, both = [], [], [], [], []
        for s in range(N_DECILES):
            ws = Wk * (dec == s)
            es, ep, en = _stats(eng, ws)
            as_, ap, an = _stats(afr, ws)
            e_list.append((es["auroc"], ep, en))
            a_list.append((as_["auroc"], ap, an))
            for pool in obj["langs"].values():
                ls, lp, ln = _stats(pool, ws)
                al_list.append((ls["auroc"], lp, ln))
            if np.isfinite(es["auroc"]) and np.isfinite(as_["auroc"]):
                eq.append(as_["auroc"] - es["auroc"])
                both.append((as_["auroc"] - es["auroc"], ep * en, ap * an))
        e_pw, a_pw, al_pw = pairs_auroc(e_list), pairs_auroc(a_list), pairs_auroc(al_list)
        if both:
            d, we, wa = (np.array(x, float) for x in zip(*both))
            out["covadj|dAUROC_engw"] = float(np.dot(d, we) / we.sum())
            out["covadj|dAUROC_afrw"] = float(np.dot(d, wa) / wa.sum())
        else:
            out["covadj|dAUROC_engw"] = out["covadj|dAUROC_afrw"] = float("nan")
        out.update({"covadj|eng_pw": e_pw, "covadj|afr_pw": a_pw, "covadj|dAUROC_pw": a_pw - e_pw,
                    "covadj|afr_langdec_pw": al_pw, "covadj|dAUROC_langdec_pw": al_pw - e_pw,
                    "covadj|dAUROC_eqw": float(np.mean(eq)) if eq else float("nan"),
                    "covadj|n_strata_eqw": float(len(eq))})
    if "labels" in parts:
        for name in ("flagged", "clean", "key_error", "flagged_gf", "clean_gf"):
            mask = ds["keeps"].get(f"is_{name}")
            if mask is None:
                continue
            e_s, a_s = eng.stats(W * mask), afr.stats(W * mask)
            out[f"labels|{name}|eng_auroc"] = e_s["auroc"]
            out[f"labels|{name}|afr_auroc"] = a_s["auroc"]
            out[f"labels|{name}|eng_acc"] = e_s["accuracy"]
            out[f"labels|{name}|afr_acc"] = a_s["accuracy"]
    return out


def evaluate_specs(ds, specs, seed=None):
    """specs: list of (label, scheme, keep_name or None, parts). Returns flat dict with
    per-model keys 'label|model|metric' and pooled keys 'label|ALL|metric'."""
    W, order = draw(ds, seed)
    out = {}
    for label, scheme, keep_name, parts in specs:
        keep = None if keep_name is None else ds["keeps"][keep_name]
        shares = None if keep is not None else keep_shares(ds, np.ones(len(ds["ids"]), bool))
        per = {m: model_contrasts(ds, m, W, order, scheme, keep, parts, shares)
               for m in ds["models"]}
        for m, d in per.items():
            for k, v in d.items():
                out[f"{label}|{m}|{k}"] = v
        for k in per[ds["models"][0]]:
            vals = np.array([per[m][k] for m in ds["models"]], float)
            out[f"{label}|ALL|{k}"] = float(np.mean(vals))
            if k.startswith("tilt|"):
                # mean over the models where the tilt is feasible, and how many those are
                fin = vals[np.isfinite(vals)]
                out[f"{label}|ALLf|{k}"] = float(fin.mean()) if fin.size else float("nan")
                out[f"{label}|ALLf|{k}|n_models"] = float(fin.size)
    for label, a, b in ds.get("diffs", ()):
        for metric in ("hardtail|dAUROC", "tilt|dAUROC", "full|dAUROC", "hardtail|dAUROC_paired"):
            ka, kb = f"{a}|ALL|{metric}", f"{b}|ALL|{metric}"
            if ka in out and kb in out:
                out[f"{label}|ALL|{metric}"] = out[ka] - out[kb]
    return out


_WORK = None


def _init_worker(cfg):
    global _WORK
    ds = build_dataset(**cfg["build"])
    ds["keeps"].update({k: np.asarray(v, bool) for k, v in cfg["keeps"].items()})
    ds["diffs"] = cfg["diffs"]
    _WORK = (ds, cfg["specs"])


def _run(seed):
    ds, specs = _WORK
    return evaluate_specs(ds, specs, seed)


def bootstrap(ds, specs, cfg, n_boot, seed, workers, task_index):
    seeds = [int(s.generate_state(1)[0])
             for s in np.random.SeedSequence([seed, task_index]).spawn(n_boot)]
    payload = {"build": cfg, "keeps": {k: v.tolist() for k, v in ds["keeps"].items()},
               "specs": specs, "diffs": ds.get("diffs", [])}
    if workers == 1:
        _init_worker(payload)
        return [_run(s) for s in seeds]
    out = []
    with mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(payload,)) as pool:
        for i, r in enumerate(pool.imap(_run, seeds, chunksize=4)):
            out.append(r)
            if (i + 1) % 200 == 0:
                print(f"  bootstrap {i + 1}/{n_boot}", flush=True)
    return out


def summarise(point, boot):
    keys = list(point)
    mat = np.array([[b.get(k, np.nan) for k in keys] for b in boot]) if boot else np.empty((0, len(keys)))
    est = {}
    for j, k in enumerate(keys):
        col = mat[:, j] if len(boot) else np.array([])
        valid = col[np.isfinite(col)]
        lo, hi = np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)
        est[k] = {"point": point[k], "lo95": float(lo), "hi95": float(hi),
                  "valid": int(len(valid)), "requested": len(boot)}
    return est


def normalise_text(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def parse_choices(choices):
    if isinstance(choices, str):
        try:
            return list(ast.literal_eval(choices))
        except (ValueError, SyntaxError):
            return [choices]
    return list(choices)


def map_to_redux(items, redux_by_subject):
    """items: dicts with id, subject, question, choices, answer (letter or index).
    redux_by_subject: subject -> list of dicts (question, choices, answer, error_type, ...).

    A match needs identical normalised question text within the subject and identical
    normalised options (in order). Near-duplicate templates ("Which of the following is
    true?") are common in MMLU, so fuzzy text matching is not used.
    """
    index = defaultdict(list)
    for s, recs in redux_by_subject.items():
        for k, r in enumerate(recs):
            index[(s, normalise_text(r["question"]))].append(k)
    out = []
    for it in items:
        s, q = it["subject"], normalise_text(it["question"])
        opts = [normalise_text(c) for c in parse_choices(it["choices"])]
        cands = index.get((s, q), [])
        full = [k for k in cands
                if [normalise_text(c) for c in parse_choices(redux_by_subject[s][k]["choices"])] == opts]
        rec = {"id": it["id"], "subject": s, "question_matches": len(cands),
               "matched": len(full) == 1, "error_type": "", "answer_agrees": ""}
        if len(full) == 1:
            r = redux_by_subject[s][full[0]]
            ans = it["answer"]
            ans_idx = "ABCD".index(ans) if isinstance(ans, str) and ans in "ABCD" else int(ans)
            rec.update(error_type=r["error_type"], answer_agrees=int(int(r["answer"]) == ans_idx),
                       redux_correct_answer=r.get("correct_answer") or "")
        out.append(rec)
    return out


def load_redux_map(cache):
    cache = Path(cache)
    if cache.exists():
        with cache.open() as f:
            recs = list(csv.DictReader(f))
        for r in recs:
            r["id"] = int(r["id"])
            r["matched"] = r["matched"] == "True"
        return recs
    from datasets import load_dataset
    from africal.run_vllm import load_raw
    raw = load_raw("afrimmlu", "eng")
    items = [{"id": i, "subject": r["subject"], "question": r["question"],
              "choices": r["choices"], "answer": r["answer"]} for i, r in enumerate(raw)]
    redux = {s: [dict(r) for r in load_dataset(REDUX_REPO, s, split="test")]
             for s in sorted({it["subject"] for it in items})}
    recs = map_to_redux(items, redux)
    cache.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in recs for k in r))
    with cache.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(recs)
    return recs


def label_masks(ds, redux):
    by_id = {r["id"]: r for r in redux}
    ids = ds["ids"]
    matched_ = np.array([bool(by_id[i]["matched"]) for i in ids])
    et = np.array([by_id[i]["error_type"] if by_id[i]["matched"] else "" for i in ids])
    flagged = matched_ & (et != "ok")
    key = matched_ & np.isin(et, KEY_ERRORS)
    gf = ds["subj"] == ds["subjects"].index(LABEL_SUBJECT)
    return {"matched": matched_, "is_flagged": flagged, "is_clean": matched_ & ~flagged,
            "is_flagged_gf": flagged & gf, "is_clean_gf": matched_ & ~flagged & gf,
            "is_key_error": key, "not_flagged": ~flagged, "not_key_error": ~key,
            "matched_clean": matched_ & ~flagged}, et


def pooled_stat(ds, keep, stat="hardtail", scheme="lomo"):
    """Pooled point estimate of the hard-tail or tilted Delta AUROC on the kept IDs.
    The tilt's subject shares follow the kept IDs; NaN if any model's tilt is infeasible."""
    W, order = draw(ds, None)
    Wk = W * keep
    vals = []
    for m in ds["models"]:
        obj = ds["per_model"][m]
        sch = obj["schemes"][scheme]
        if stat == "hardtail":
            a = obj["afr"].stats(Wk)["auroc"]
            sel, _ = sch["selector"].adaptive(order[keep[order]])
            vals.append(a - obj["eng"].stats(sel)["auroc"])
        elif stat == "tilt":
            view = {"per_model": {m: {"eng": obj["eng"], "diff_z": sch["diff_z"]}},
                    "subj": ds["subj"], "shares": keep_shares(ds, keep)}
            vals.append(rss.difficulty_tilted_contrast(view, m, obj["afr"], Wk)["dAUROC"])
        else:
            raise ValueError(stat)
    return float(np.mean(vals))


def jackknife_influence(ds, keep=None, scheme="lomo", stat="hardtail"):
    """influence[j] = theta(kept) - theta(kept without item j): positive = item raises theta."""
    keep = np.ones(len(ds["ids"]), bool) if keep is None else keep.copy()
    base = pooled_stat(ds, keep, stat, scheme)
    infl = np.full(len(ds["ids"]), np.nan)
    for j in np.flatnonzero(keep):
        k2 = keep.copy()
        k2[j] = False
        infl[j] = base - pooled_stat(ds, k2, stat, scheme)
    return base, infl


def removals_to_flip(ds, influence, max_steps=60, greedy=False, scheme="lomo",
                     stat="hardtail", direction=1):
    """Remove items in order of influence until the pooled estimate changes sign.

    direction=+1: remove the items that raise theta most until theta <= 0 (for a
    positive estimate); direction=-1: remove those that lower it most until theta >= 0.
    greedy=True recomputes the influences after every removal. Returns (k or None, path).
    """
    keep = np.ones(len(ds["ids"]), bool)
    path = []
    infl = influence.copy()
    for step in range(max_steps):
        cand = np.where(keep & np.isfinite(infl), direction * infl, -np.inf)
        j = int(np.argmax(cand))
        keep[j] = False
        theta = pooled_stat(ds, keep, stat, scheme)
        path.append((int(ds["ids"][j]), theta))
        if direction * theta <= 0:
            return step + 1, path
        if greedy:
            _, infl = jackknife_influence(ds, keep, scheme, stat)
    return None, path


def donor_subset_control(ds, scheme, max_subsets=500, seed=SEED):
    """For each target whose ``scheme`` donor set is smaller than leave-one-model-out,
    compare the out-of-family donor set with every same-size subset of the LOMO donors
    (sampled if there are more than ``max_subsets``): per-model hard-tail Delta AUROC and
    Spearman(own English ID accuracy, donor accuracy). Separates the effect of losing
    in-family donors from the effect of having fewer donors."""
    rng = np.random.default_rng(seed)
    W, order = draw(ds, None)
    out = {}
    pooled_ctrl = []
    for m in ds["models"]:
        obj = ds["per_model"][m]
        lomo = sorted(obj["schemes"]["lomo"]["donors"])
        fam = sorted(obj["schemes"][scheme]["donors"])
        a_full = obj["afr"].stats(W)["auroc"]

        def evaluate_donors(donors):
            acc = weighted_donor_accuracy(ds["rows"], {d: 1.0 for d in donors}, ds["ids"])
            score = np.array([acc[i] for i in ds["ids"]])
            sel, _ = Selection(obj["eng"], obj["afr"], score, np.zeros(len(score), int)).adaptive(order)
            return (a_full - obj["eng"].stats(sel)["auroc"],
                    float(spearmanr(obj["eng_id_acc"], score).correlation))

        if len(fam) == len(lomo):
            d0, _ = evaluate_donors(lomo)
            pooled_ctrl.append(d0)
            continue
        combos = list(combinations(lomo, len(fam)))
        if len(combos) > max_subsets:
            combos = [combos[k] for k in rng.choice(len(combos), max_subsets, replace=False)]
        vals = np.array([evaluate_donors(c) for c in combos])
        d_f, r_f = evaluate_donors(fam)
        n_in_family = np.array([sum(model_family(x, scheme == "lfo_qwen") ==
                                    model_family(m, scheme == "lfo_qwen") for x in c) for c in combos])
        pooled_ctrl.append(float(vals[:, 0].mean()))
        out[m] = {"k": len(fam), "n_subsets": len(combos),
                  "dAUROC_out_of_family": d_f, "dAUROC_subset_mean": float(vals[:, 0].mean()),
                  "dAUROC_subset_sd": float(vals[:, 0].std()),
                  "dAUROC_percentile": float(np.mean(vals[:, 0] < d_f)),
                  "rho_out_of_family": r_f, "rho_subset_mean": float(vals[:, 1].mean()),
                  "rho_percentile": float(np.mean(vals[:, 1] < r_f)),
                  "rho_by_n_in_family": {int(n): float(vals[n_in_family == n, 1].mean())
                                         for n in np.unique(n_in_family)},
                  "dAUROC_by_n_in_family": {int(n): float(vals[n_in_family == n, 0].mean())
                                            for n in np.unique(n_in_family)}}
    out["pooled_size_matched_control"] = float(np.mean(pooled_ctrl))
    return out


def language_difficulty(ds, n_boot=1000, seed=SEED, n_splits=200):
    rows, by_lang, models, ids = ds["rows"], ds["by_lang"], ds["models"], ds["ids"]

    def acc_matrix(lang):
        """[model, id] accuracy (NaN where missing)."""
        mat = np.full((len(models), len(ids)), np.nan)
        for a, m in enumerate(models):
            src = rows[m]["eng"] if lang == "eng" else by_lang[m].get(lang, {})
            for j, i in enumerate(ids):
                recs = src.get(i, ())
                if recs:
                    mat[a, j] = np.mean([c for _, c in recs])
        return mat

    eng = acc_matrix("eng")
    rng = np.random.default_rng(seed)
    boot_idx = [rng.integers(0, len(ids), len(ids)) for _ in range(n_boot)]
    splits = [rng.permutation(len(models)) for _ in range(n_splits)]

    def split_half(mat):
        rs = []
        for p in splits:
            h = len(models) // 2
            a, b = np.nanmean(mat[p[:h]], 0), np.nanmean(mat[p[h:]], 0)
            ok = np.isfinite(a) & np.isfinite(b)
            r = spearmanr(a[ok], b[ok]).correlation
            rs.append(2 * r / (1 + r))
        return float(np.mean(rs))

    def rho(x, y):
        ok = np.isfinite(x) & np.isfinite(y)
        return spearmanr(x[ok], y[ok]).correlation

    rel_eng = split_half(eng)
    out = {"eng_split_half": rel_eng, "langs": {}}
    afr_all = []
    for lang in ds["langs"]:
        mat = acc_matrix(lang)
        afr_all.append(mat)
        e_all, l_all = np.nanmean(eng, 0), np.nanmean(mat, 0)
        r_all = rho(e_all, l_all)
        boots = [rho(e_all[b], l_all[b]) for b in boot_idx]
        # cross-fitted: for each target model, donors = the other models, in both languages
        cf = []
        for a in range(len(models)):
            mask = np.arange(len(models)) != a
            cf.append(rho(np.nanmean(eng[mask], 0), np.nanmean(mat[mask], 0)))
        rel = split_half(mat)
        acc = float(np.nanmean(mat))
        out["langs"][lang] = {
            "rho_all": float(r_all), "lo95": float(np.quantile(boots, 0.025)),
            "hi95": float(np.quantile(boots, 0.975)), "rho_crossfit_mean": float(np.mean(cf)),
            "split_half": rel,
            "disattenuated": float(r_all / np.sqrt(rel_eng * rel)) if rel > 0 else float("nan"),
            "accuracy": acc}
    afr = np.nanmean(np.stack(afr_all), axis=0)  # [model, id] mean over languages
    e_all, a_all = np.nanmean(eng, 0), np.nanmean(afr, 0)
    boots = [rho(e_all[b], a_all[b]) for b in boot_idx]
    out["african_pooled"] = {"rho_all": float(rho(e_all, a_all)),
                             "lo95": float(np.quantile(boots, 0.025)),
                             "hi95": float(np.quantile(boots, 0.975)),
                             "split_half": split_half(afr)}
    out["african_pooled"]["disattenuated"] = (out["african_pooled"]["rho_all"]
                                              / np.sqrt(rel_eng * out["african_pooled"]["split_half"]))
    # subject-level relative difficulty
    if ds["has_subjects"]:
        out["subjects"] = {}
        for k, s in enumerate(ds["subjects"]):
            g = ds["subj"] == k
            out["subjects"][s] = {"eng_acc": float(np.nanmean(eng[:, g])),
                                  "afr_acc": float(np.nanmean(afr[:, g]))}
    # overlap of the hardest IDs by English and by pooled-African all-model accuracy;
    # the overlap expected by chance is HARDEST_SHARE
    k_hard = int(round(HARDEST_SHARE * len(ids)))
    he = set(np.argsort(e_all, kind="stable")[:k_hard])
    ha = set(np.argsort(a_all, kind="stable")[:k_hard])
    out["hardest_overlap"] = len(he & ha) / k_hard
    out["afr_acc_in_eng_hardest"] = float(np.mean(a_all[sorted(he)]))
    out["afr_acc_elsewhere"] = float(np.mean(np.delete(a_all, sorted(he))))
    # residual DIF: items whose rank percentile differs by > 0.5 between English and pooled African
    pe, pa = rankdata(e_all) / len(e_all), rankdata(a_all) / len(a_all)
    out["dif_rank_shift_gt_0.5"] = int(np.sum(np.abs(pe - pa) > 0.5))
    out["n_items"] = len(ids)
    return out, e_all, a_all


def specs_for(ds, with_labels):
    specs = [("base", "lomo", None, ("hardtail", "tilt", "curve", "langpool", "covadj")
              + (("labels",) if with_labels else ()))]
    for scheme in SCHEMES[1:]:
        specs.append((scheme, scheme, None, ("hardtail", "tilt", "curve")))
    if with_labels:
        for k in ("not_flagged", "not_key_error", "matched", "matched_clean", "not_consensus_wrong"):
            specs.append((f"lab_{k}", "lomo", k, ("hardtail", "tilt", "curve")))
    if ds["has_subjects"]:
        for s in ds["subjects"]:
            specs.append((f"loso_{s}", "lomo", f"loso_{s}", ("hardtail", "tilt")))
    return specs


def redux_label_summary(ds, redux, et):
    by_id = {r["id"]: r for r in redux}
    ids = ds["ids"]
    k = ds["keeps"]
    out = {"n_afrimmlu_items": len(redux), "n_matched": int(sum(r["matched"] for r in redux)),
           "question_text_only_matches": int(sum(int(r["question_matches"]) > 0 and not r["matched"]
                                                 for r in redux)),
           "n_shared": len(ids), "n_matched_shared": int(k["matched"].sum()),
           "n_flagged": int(k["is_flagged"].sum()), "n_key_error": int(k["is_key_error"].sum()),
           "answer_disagreements": int(sum(r["matched"] and str(r["answer_agrees"]) in ("0", "False")
                                           for r in redux)),
           "error_types": {t: int(np.sum(et == t)) for t in sorted(set(et)) if t}}
    out["by_subject"] = {}
    for j, s in enumerate(ds["subjects"]):
        g = ds["subj"] == j
        out["by_subject"][s] = {"n": int(g.sum()), "matched": int((g & k["matched"]).sum()),
                                "flagged": int((g & k["is_flagged"]).sum()),
                                "key_error": int((g & k["is_key_error"]).sum())}
    # hard tail vs rest (point selection per model)
    ht = []
    for m in ds["models"]:
        sel, _ = ds["per_model"][m]["schemes"]["lomo"]["selector"].adaptive(np.arange(len(ids)))
        in_ht = sel > 0
        mt = k["matched"]
        ht.append({"model": m,
                   "ht_matched": int((in_ht & mt).sum()), "ht_flagged": int((in_ht & k["is_flagged"]).sum()),
                   "rest_matched": int((~in_ht & mt).sum()),
                   "rest_flagged": int((~in_ht & k["is_flagged"]).sum())})
    out["hardtail"] = ht
    out["hardtail_by_subject"] = {}
    for j, s in enumerate(ds["subjects"]):
        g = ds["subj"] == j
        num_ht = den_ht = num_r = den_r = 0
        for m in ds["models"]:
            sel, _ = ds["per_model"][m]["schemes"]["lomo"]["selector"].adaptive(np.arange(len(ids)))
            in_ht = (sel > 0) & g & k["matched"]
            rest = (sel == 0) & g & k["matched"]
            num_ht += int((in_ht & k["is_flagged"]).sum())
            den_ht += int(in_ht.sum())
            num_r += int((rest & k["is_flagged"]).sum())
            den_r += int(rest.sum())
        out["hardtail_by_subject"][s] = {"ht_flagged": num_ht, "ht_matched": den_ht,
                                         "rest_flagged": num_r, "rest_matched": den_r}
    total = {key: sum(h[key] for h in ht)
             for key in ("ht_flagged", "ht_matched", "rest_flagged", "rest_matched")}
    out["hardtail_rate"] = total["ht_flagged"] / total["ht_matched"]
    out["rest_rate"] = total["rest_flagged"] / total["rest_matched"]
    # deciles of the mean (over targets) cross-fitted Rasch difficulty
    bmean = np.mean([ds["per_model"][m]["schemes"]["lomo"]["diff"] for m in ds["models"]], 0)
    dec = rss.assign_quantile_strata(bmean, N_DECILES)
    out["deciles"] = []
    for s in range(N_DECILES):
        g = dec == s
        out["deciles"].append({"decile": s + 1, "n": int(g.sum()),
                               "matched": int((g & k["matched"]).sum()),
                               "flagged": int((g & k["is_flagged"]).sum()),
                               "key_error": int((g & k["is_key_error"]).sum()),
                               LABEL_SUBJECT: int((g & (ds["subj"] == ds["subjects"].index(LABEL_SUBJECT))).sum())})
    out["flagged_items"] = [{"id": int(i), "subject": ds["subjects"][ds["subj"][j]],
                             "error_type": by_id[int(i)]["error_type"],
                             "difficulty_decile": int(dec[j]) + 1}
                            for j, i in enumerate(ids) if k["is_flagged"][j]]
    return out


def run_task(task, n_boot, workers, seed, out_root, task_index):
    t0 = time.monotonic()
    cfg = {"task": task, **TASKS[task]}
    ds = build_dataset(**cfg)
    print(f"[{task}] built in {time.monotonic() - t0:.0f}s: {len(ds['models'])} models, "
          f"{len(ds['ids'])} IDs", flush=True)
    tdir = Path(out_root) / task
    tdir.mkdir(parents=True, exist_ok=True)
    result = {"task": task, "models": ds["models"], "n_ids": len(ds["ids"]),
              "subjects": ds["subjects"], "n_boot": n_boot, "seed": seed}
    redux = None
    if task == "afrimmlu_tp":
        redux = load_redux_map(REDUX_MAP)
        masks, et = label_masks(ds, redux)
        ds["keeps"].update(masks)
        result["redux_labels"] = redux_label_summary(ds, redux, et)
        # items whose English accuracy, averaged over all models, is at most 0.05,
        # whatever MMLU-Redux says
        acc_all = np.mean([ds["per_model"][m]["eng_id_acc"] for m in ds["models"]], 0)
        ds["keeps"]["not_consensus_wrong"] = acc_all > 0.05
        result["redux_labels"]["n_consensus_wrong"] = int((acc_all <= 0.05).sum())
    if ds["has_subjects"]:
        for k, s in enumerate(ds["subjects"]):
            ds["keeps"][f"loso_{s}"] = ds["subj"] != k
    ds["diffs"] = [(f"{s}-lomo", s, "base") for s in SCHEMES[1:]]
    if redux is not None:
        ds["diffs"] += [(f"lab_{k}-base", f"lab_{k}", "base")
                        for k in ("not_flagged", "not_key_error", "matched", "matched_clean",
                                  "not_consensus_wrong")]
        ds["diffs"] += [("lab_matched_clean-lab_matched", "lab_matched_clean", "lab_matched")]
    specs = specs_for(ds, redux is not None)
    point = evaluate_specs(ds, specs, None)
    print(f"[{task}] point done {time.monotonic() - t0:.0f}s; base hard tail "
          f"{point['base|ALL|hardtail|dAUROC']:+.4f}, tilt {point['base|ALL|tilt|dAUROC']:+.4f}",
          flush=True)
    boot = bootstrap(ds, specs, cfg, n_boot, seed, workers, task_index) if n_boot else []
    est = summarise(point, boot)
    # Spearman correlation of the target's own English accuracy with each donor score
    result["donor_correlation"] = {}
    for m in ds["models"]:
        obj = ds["per_model"][m]
        result["donor_correlation"][m] = {
            "donors_" + s: sorted(obj["schemes"][s]["donors"]) for s in SCHEMES}
        for s in SCHEMES:
            sch = obj["schemes"][s]
            result["donor_correlation"][m][s] = float(spearmanr(obj["eng_id_acc"], sch["donor"]).correlation)
        base_sel, _ = obj["schemes"]["lomo"]["selector"].adaptive(np.arange(len(ds["ids"])))
        for s in SCHEMES[1:]:
            sel, _ = obj["schemes"][s]["selector"].adaptive(np.arange(len(ds["ids"])))
            a, b = base_sel > 0, sel > 0
            result["donor_correlation"][m][f"jaccard_{s}"] = float((a & b).sum() / (a | b).sum())
            result["donor_correlation"][m][f"rho_donor_{s}"] = float(
                spearmanr(obj["schemes"]["lomo"]["donor"], obj["schemes"][s]["donor"]).correlation)
    # jackknife influence of each item on the pooled hard-tail contrast
    base, infl = jackknife_influence(ds)
    sign = 1 if base > 0 else -1
    k_one, path_one = removals_to_flip(ds, infl, direction=sign)
    k_greedy, path_greedy = removals_to_flip(ds, infl, greedy=True, max_steps=40, direction=sign)
    hard_count = np.zeros(len(ds["ids"]), int)
    for m in ds["models"]:
        sel, _ = ds["per_model"][m]["schemes"]["lomo"]["selector"].adaptive(np.arange(len(ds["ids"])))
        hard_count += sel > 0
    donor_mean = np.mean([ds["per_model"][m]["schemes"]["lomo"]["donor"] for m in ds["models"]], 0)
    eng_acc_all = np.mean([ds["per_model"][m]["eng_id_acc"] for m in ds["models"]], 0)
    by_id = {r["id"]: r for r in redux} if redux else {}
    top = np.argsort(-np.nan_to_num(infl, nan=-np.inf))[:20]
    result["jackknife"] = {
        "base": base, "influence_sum_positive": float(np.nansum(infl[infl > 0])),
        "influence_sd": float(np.nanstd(infl)),
        "k_flip_oneshot": k_one, "path_oneshot": path_one,
        "k_flip_greedy": k_greedy, "path_greedy": path_greedy,
        "top20": [{"id": int(ds["ids"][j]), "subject": ds["subjects"][ds["subj"][j]],
                   "influence": float(infl[j]), "donor_acc_mean": float(donor_mean[j]),
                   "eng_acc_all_models": float(eng_acc_all[j]),
                   "n_models_in_hard_tail": int(hard_count[j]),
                   "redux": (by_id[int(ds["ids"][j])]["error_type"] or "unmatched") if by_id else ""}
                  for j in top],
        "most_negative": [{"id": int(ds["ids"][j]), "influence": float(infl[j])}
                          for j in np.argsort(np.nan_to_num(infl, nan=np.inf))[:5]]}
    # the same for the difficulty-tilted contrast
    base_t, infl_t = jackknife_influence(ds, stat="tilt")
    k_t, path_t = removals_to_flip(ds, infl_t, max_steps=80, stat="tilt",
                                   direction=1 if base_t > 0 else -1)
    result["jackknife"].update({"tilt_base": base_t, "tilt_influence_sd": float(np.nanstd(infl_t)),
                             "k_flip_tilt_oneshot": k_t, "path_tilt_oneshot": path_t})
    for scheme in ("lfo", "lfo_qwen"):
        result[f"donor_size_control_{scheme}"] = donor_subset_control(ds, scheme)
    if ds["has_subjects"]:
        result["jackknife"]["influence_by_subject"] = {
            s: float(np.nansum(infl[ds["subj"] == k])) for k, s in enumerate(ds["subjects"])}
    np.savetxt(tdir / "jackknife_influence.csv",
               np.c_[ds["ids"], infl, donor_mean, hard_count], delimiter=",",
               header="id,influence,donor_acc_mean,n_models_in_hard_tail", comments="")
    result["language_difficulty"], _, _ = language_difficulty(ds)
    result["estimates"] = est
    (tdir / "results.json").write_text(json.dumps(result, indent=1, default=float))
    print(f"[{task}] done in {time.monotonic() - t0:.0f}s", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", default="afrimmlu_tp,afrixnli_tp")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    for task in args.tasks.split(","):
        run_task(task, args.n_boot, args.workers, args.seed, args.out, list(TASKS).index(task))


if __name__ == "__main__":
    main()
