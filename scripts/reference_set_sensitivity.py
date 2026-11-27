#!/usr/bin/env python3
"""Sensitivity of the African-English confidence gap to the English reference set.

Feeds Section 5.1, Fig. 1 and Appendix B. Per task and model: the gap against English
restricted to its hardest items, against an accuracy-matched English reference built by
entropy balancing or by difficulty tilting, within difficulty quintiles, as a
covariate-adjusted AUROC over difficulty deciles, and a Murphy decomposition of the Brier score.

    python -m scripts.reference_set_sensitivity
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize

from scripts import matched_accuracy_bootstrap as matched
from scripts.response_subject_support import Selection, WeightedPool

QS = tuple(round(k / 10, 1) for k in range(10))
TILT_LAMBDA_MAX = 30.0  # bracket for the difficulty tilt; beyond this the weights sit on a few IDs
# Named model subsets; "7b+" drops the two models below 7B.
MODEL_SETS = {"all": None,
              "7b+": ("exclude", ("Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct"))}
N_BINS = 15
N_QUINTILES = 5
N_DECILES = 10

TASKS = {
    "afrimmlu_tp": {
        "path": "results/analysis/items_lad10_afrimmlu_tp.csv",
        "subject_path": "results/analysis/afrimmlu_id_subject.csv",
        "label": "AfriMMLU, token probability, ten models",
    },
    "afrixnli_tp": {
        "path": "results/analysis/items_cap7_afrixnli_tp.csv",
        "subject_path": None,
        "label": "AfriXNLI, token probability, seven models",
    },
    "afrimmlu_verb": {
        "path": "results/analysis/items_cap7_afrimmlu_verb.csv",
        "subject_path": "results/analysis/afrimmlu_id_subject.csv",
        "label": "AfriMMLU, verbalised, seven models",
    },
    "afrixnli_verb": {
        "path": "results/analysis/items_cap7_afrixnli_verb.csv",
        "subject_path": None,
        "label": "AfriXNLI, verbalised, seven models",
    },
}


def load_by_language(path):
    """by_lang[model][lang][id] = [(conf, correct), ...] for African languages."""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    seen = {}
    with open(path) as handle:
        for r in csv.DictReader(handle):
            lang = r["lang"]
            if lang == "eng" or matched.TIER.get(lang, -1) not in (0, 1, 2):
                continue
            key = (r["model"], lang, int(r["id"]), int(r["rotation"]))
            rec = (float(r["conf"]), int(r["correct"]))
            if key in seen:
                if seen[key] != rec:
                    raise ValueError(f"Conflicting duplicate item row for {key}")
                continue
            seen[key] = rec
            out[key[0]][lang][key[2]].append(rec)
    return out


def fit_rasch(model_idx, item_idx, n_correct, n_total, n_models, n_items, ridge=0.01):
    """Fit logit P(correct) = theta[model] - b[item] by penalised binomial likelihood.

    Each observation is a (model, item) pair with ``n_correct`` successes out of
    ``n_total`` rotations. A ridge penalty ``ridge/2 * (|theta|^2 + |b|^2)`` identifies
    the location and keeps items answered correctly (or wrongly) by every model finite.
    Returns (theta, b); larger b is a harder item.
    """
    model_idx = np.asarray(model_idx, int)
    item_idx = np.asarray(item_idx, int)
    k = np.asarray(n_correct, float)
    n = np.asarray(n_total, float)

    def objective(params):
        theta, b = params[:n_models], params[n_models:]
        eta = theta[model_idx] - b[item_idx]
        # binomial NLL: n*log(1+e^eta) - k*eta, computed stably
        nll = np.sum(n * np.logaddexp(0.0, eta) - k * eta)
        resid = n / (1.0 + np.exp(-eta)) - k  # d nll / d eta
        g_theta = np.bincount(model_idx, weights=resid, minlength=n_models) + ridge * theta
        g_b = -np.bincount(item_idx, weights=resid, minlength=n_items) + ridge * b
        return nll + 0.5 * ridge * np.dot(params, params), np.r_[g_theta, g_b]

    res = minimize(objective, np.zeros(n_models + n_items), jac=True, method="L-BFGS-B",
                   options={"maxiter": 5000, "gtol": 1e-9, "ftol": 1e-14})
    if not res.success:
        raise RuntimeError(f"Rasch fit did not converge: {res.message}")
    return res.x[:n_models], res.x[n_models:]


def rasch_crossfit_difficulty(rows, target_model, ridge=0.01):
    """b[id] from English responses of every model except ``target_model``."""
    donors = [m for m in sorted(rows) if m != target_model]
    ids = sorted({i for m in donors for i in rows[m]["eng"]})
    item_pos = {i: j for j, i in enumerate(ids)}
    mi, ii, kk, nn = [], [], [], []
    for a, m in enumerate(donors):
        for i, recs in rows[m]["eng"].items():
            if not recs:
                continue
            mi.append(a)
            ii.append(item_pos[i])
            kk.append(sum(c for _, c in recs))
            nn.append(len(recs))
    _, b = fit_rasch(mi, ii, kk, nn, len(donors), len(ids), ridge=ridge)
    return {i: float(b[item_pos[i]]) for i in ids}


def assign_quantile_strata(values, n_strata=N_QUINTILES, seed=20261106):
    """Equal-size strata of ``values`` (0 = smallest, i.e. easiest difficulty).

    Ranks are formed with a seeded random tie-break. Rasch difficulty is a function of
    an item's donor total score, so large tie blocks occur (for weaker target models
    more than a fifth of AfriMMLU IDs are answered correctly by every donor model in
    every rotation); threshold-based quintiles would leave the easiest stratum empty.
    Items in a tie block are exchangeable with respect to difficulty.
    """
    values = np.asarray(values, float)
    n = len(values)
    tiebreak = np.random.default_rng(seed).permutation(n)
    order = np.lexsort((tiebreak, values))
    ranks = np.empty(n, int)
    ranks[order] = np.arange(n)
    return (ranks * n_strata) // n


def weighted_quantile_threshold(values, weights, q):
    """numpy's linear quantile of ``values`` repeated ``weights`` (integer) times."""
    return float(np.quantile(np.repeat(values, np.asarray(weights, int)), q))


def weighted_auroc(conf, correct, weights):
    """Mann-Whitney AUROC with row weights; ties count one half."""
    conf = np.asarray(conf, float)
    y = np.asarray(correct, float)
    w = np.asarray(weights, float)
    order = np.argsort(conf, kind="stable")
    c, y, w = conf[order], y[order], w[order]
    starts = np.r_[0, np.flatnonzero(np.diff(c)) + 1]
    pos = np.add.reduceat(w * y, starts)
    neg = np.add.reduceat(w * (1 - y), starts)
    npos, nneg = pos.sum(), neg.sum()
    if npos <= 0 or nneg <= 0:
        return float("nan")
    return float(np.dot(pos, np.cumsum(neg) - 0.5 * neg) / (npos * nneg))


def weighted_bins(conf, weights, n_bins=N_BINS):
    """Equal-weight-mass bin index per row (inverted-CDF weighted quantile edges)."""
    conf = np.asarray(conf, float)
    w = np.asarray(weights, float)
    order = np.argsort(conf, kind="stable")
    cum = np.cumsum(w[order])
    total = cum[-1]
    probs = np.linspace(0, 1, n_bins + 1)[1:-1]
    pos = np.minimum(np.searchsorted(cum, probs * total - 1e-12 * total, side="left"),
                     len(cum) - 1)
    edges = np.unique(np.r_[0.0, conf[order][pos], 1.0])
    return np.digitize(conf, edges[1:-1], right=False)


def weighted_ece(conf, correct, weights, n_bins=N_BINS):
    conf = np.asarray(conf, float)
    y = np.asarray(correct, float)
    w = np.asarray(weights, float)
    total = w.sum()
    if total <= 0:
        return float("nan")
    idx = weighted_bins(conf, w, n_bins)
    gap = np.bincount(idx, weights=w * (y - conf))
    return float(np.abs(gap).sum() / total)


def pool_bin_boundaries(pool, w_rows, n_bins=N_BINS):
    """Row boundaries of WeightedPool.stats' equal-mass bins (sorted-row indices)."""
    n = int(w_rows.sum())
    cumulative = np.cumsum(w_rows)
    ranks = np.linspace(0, n - 1, n_bins + 1)
    lower, upper = np.floor(ranks).astype(int), np.ceil(ranks).astype(int)
    clo = pool.c[np.searchsorted(cumulative, lower, side="right")]
    chi = pool.c[np.searchsorted(cumulative, upper, side="right")]
    edges = clo + (chi - clo) * (ranks - lower)
    edges[0], edges[-1] = 0.0, 1.0
    edges = np.unique(edges)
    return np.r_[0, np.searchsorted(pool.c, edges[1:-1], side="left"), len(w_rows)]


def pool_murphy(pool, weights, n_bins=N_BINS):
    """Reliability, resolution, uncertainty for an ID-weighted WeightedPool."""
    nan = {k: float("nan") for k in ("reliability", "resolution", "uncertainty",
                                     "binned_brier", "brier", "resolution_share")}
    w = np.asarray(weights)[pool.id_index].astype(float)
    total = w.sum()
    if total <= 0:
        return nan
    bounds = pool_bin_boundaries(pool, w, n_bins)
    cw = np.r_[0.0, np.cumsum(w)][bounds]
    cy = np.r_[0.0, np.cumsum(w * pool.y)][bounds]
    cc = np.r_[0.0, np.cumsum(w * pool.c)][bounds]
    nk, yk, ck = np.diff(cw), np.diff(cy), np.diff(cc)
    keep = nk > 0
    nk, ok, fk = nk[keep], yk[keep] / nk[keep], ck[keep] / nk[keep]
    base = float(np.dot(w, pool.y) / total)
    rel = float(np.sum(nk * (fk - ok) ** 2) / total)
    res = float(np.sum(nk * (ok - base) ** 2) / total)
    unc = base * (1 - base)
    brier = float(np.dot(w, (pool.c - pool.y) ** 2) / total)
    return {"reliability": rel, "resolution": res, "uncertainty": unc,
            "binned_brier": rel - res + unc, "brier": brier,
            "resolution_share": res / unc if unc > 0 else float("nan")}


def entropy_balance(features, base_weights, target, tol=1e-7, max_iter=200):
    """Hainmueller (2012) entropy balancing via Newton's method on the convex dual.

    Finds weights p_j proportional to base_j * exp(lambda . (x_j - target)) whose
    weighted feature means equal ``target``. Returns (weights summing to 1, info);
    weights is None when the target lies outside the interior of the convex hull of
    the supported features (no solution) or Newton fails to reach ``tol``.
    """
    x = np.atleast_2d(np.asarray(features, float))
    if x.shape[0] == 1 and np.ndim(features) == 1:
        x = x.T
    base = np.asarray(base_weights, float)
    target = np.atleast_1d(np.asarray(target, float))
    keep = base > 0
    g = x[keep] - target
    logb = np.log(base[keep])
    lam = np.zeros(g.shape[1])

    def dual(v):
        z = logb + g @ v
        zmax = z.max()
        return zmax + np.log(np.exp(z - zmax).sum())

    info = {"converged": False, "iterations": 0, "max_abs_residual": float("nan")}
    for it in range(max_iter):
        z = logb + g @ lam
        p = np.exp(z - z.max())
        p /= p.sum()
        grad = p @ g
        info.update(iterations=it, max_abs_residual=float(np.max(np.abs(grad))))
        if info["max_abs_residual"] < tol:
            info["converged"] = True
            break
        hess = (g * p[:, None]).T @ g - np.outer(grad, grad)
        step = np.linalg.lstsq(hess + 1e-12 * np.eye(len(lam)), grad, rcond=None)[0]
        f0, t = dual(lam), 1.0
        while t > 1e-10 and dual(lam - t * step) > f0 - 1e-4 * t * np.dot(grad, step):
            t *= 0.5
        if t <= 1e-10:
            break
        lam = lam - t * step
    if not info["converged"]:
        return None, info
    weights = np.zeros(len(base))
    weights[keep] = p
    return weights, info


def min_attainable_accuracy(acc, subj, base, shares):
    """Lowest weighted accuracy reachable with the given subject shares (hull bound)."""
    acc, subj, base = np.asarray(acc, float), np.asarray(subj, int), np.asarray(base, float)
    total = 0.0
    for k, share in enumerate(shares):
        mask = (subj == k) & (base > 0)
        if share > 0:
            if not mask.any():
                return float("nan")
            total += share * float(acc[mask].min())
    return total


def kish_ess(weights):
    w = np.asarray(weights, float)
    return float(w.sum() ** 2 / np.dot(w, w)) if w.sum() > 0 else float("nan")


def select_models(available, spec):
    """Resolve a MODEL_SETS name or a comma-separated model list against ``available``."""
    available = sorted(available)
    if spec in (None, "", "all"):
        return available
    if spec in MODEL_SETS:
        _, names = MODEL_SETS[spec]
        return [m for m in available if m not in names]
    wanted = [m.strip() for m in spec.split(",") if m.strip()]
    missing = sorted(set(wanted) - set(available))
    if missing:
        raise ValueError(f"Models not in the input: {missing}")
    return sorted(wanted)


def load_difficulty_csv(path):
    """External per-ID English difficulty from a CSV with columns ``id`` and ``difficulty``.

    Larger values mean harder items (e.g. an error rate or an IRT difficulty). Other
    columns are ignored. Returns {id: difficulty}.
    """
    out = {}
    with open(path) as handle:
        reader = csv.DictReader(handle)
        missing = {"id", "difficulty"} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing column(s) {sorted(missing)}")
        for r in reader:
            i, d = int(r["id"]), float(r["difficulty"])
            if i in out:
                raise ValueError(f"{path}: duplicate id {i}")
            if not np.isfinite(d):
                raise ValueError(f"{path}: non-finite difficulty for id {i}")
            out[i] = d
    return out


def _shared_ids(rows, models):
    return sorted(set.intersection(*(set(rows[m]["eng"]) & set(rows[m]["afr"]) for m in models)))


def load_dataset(task, path, subject_path, label=None, fold_seed=0, ridge=0.01, models=None,
                 difficulty=None, id_subset=None):
    """Load one task's per-item outputs and fit each model's difficulty and pools.

    The analysis uses the question IDs shared by every model in English and in the African
    pool (all African languages pooled row-wise per ID). ``models`` is a MODEL_SETS name or
    a comma-separated list; unselected models are dropped before fitting, so they are not
    difficulty donors either. ``difficulty`` ({id: value}, larger = harder) replaces the
    cross-fitted Rasch difficulty and the hard tail's donor score for every target model;
    ``id_subset`` restricts the IDs. IDs outside either are dropped before fitting.
    """
    rows = matched.load(path)
    by_lang = load_by_language(path)
    keep = select_models(rows, models)
    rows = {m: rows[m] for m in keep}
    by_lang = {m: by_lang[m] for m in keep}
    models = sorted(rows)
    shared_before = _shared_ids(rows, models)
    restrict = None
    if id_subset is not None:
        restrict = {int(i) for i in id_subset}
    if difficulty is not None:
        difficulty = {int(i): float(v) for i, v in difficulty.items()}
        restrict = set(difficulty) if restrict is None else restrict & set(difficulty)
    if restrict is not None:
        # In-place deletion keeps the defaultdicts that WeightedPool relies on.
        for m in models:
            for by_id in (rows[m]["eng"], rows[m]["afr"], *by_lang[m].values()):
                for i in [i for i in by_id if i not in restrict]:
                    del by_id[i]
    shared = _shared_ids(rows, models)
    if not shared:
        raise ValueError("No common question IDs")
    if subject_path:
        with open(subject_path) as f:
            subj_of = {int(r["id"]): r["subject"] for r in csv.DictReader(f)}
        if set(shared) - subj_of.keys():
            raise ValueError("Missing subject labels")
        subjects = sorted({subj_of[i] for i in shared})
        subj = np.array([subjects.index(subj_of[i]) for i in shared])
    else:
        subjects, subj = ["all"], np.zeros(len(shared), int)
    groups = {s: np.flatnonzero(subj == k) for k, s in enumerate(subjects)}
    shares = np.array([len(groups[s]) / len(shared) for s in subjects])
    fold_map = matched.make_fold_map(shared, seed=fold_seed)
    langs = sorted({lang for m in models for lang in by_lang[m]})
    per_model = {}
    for m in models:
        if difficulty is None:
            b_all = rasch_crossfit_difficulty(rows, m, ridge=ridge)
            diff = np.array([b_all[i] for i in shared])
            donor_by_id = matched.crossfit_difficulty(rows, m)
            donor = [donor_by_id[i] for i in shared]
        else:
            diff = np.array([difficulty[i] for i in shared])
            # Selection takes the lowest scores first (donor accuracy: hardest first), so
            # the donor score is minus the difficulty.
            donor = list(-diff)
        eng = WeightedPool(rows[m]["eng"], shared)
        afr = WeightedPool(rows[m]["afr"], shared)
        lang_pools = {}
        for lang in langs:
            if any(by_lang[m][lang].get(i) for i in shared):
                lang_pools[lang] = WeightedPool(by_lang[m][lang], shared)
        per_model[m] = {
            "diff": diff, "diff_z": (diff - diff.mean()) / diff.std(),
            "donor": np.array(donor),
            "strata": assign_quantile_strata(diff),
            "deciles": assign_quantile_strata(diff, N_DECILES), "eng": eng, "afr": afr,
            "langs": lang_pools,
            "selector": Selection(eng, afr, donor, [fold_map[i] for i in shared]),
            "eng_id_acc": np.divide(eng.id_y, eng.id_n, out=np.full(len(shared), np.nan),
                                    where=eng.id_n > 0),
        }
    return {"task": task, "label": label or task, "path": path, "models": models,
            "ids": shared, "subjects": subjects, "subj": subj, "groups": groups,
            "shares": shares, "langs": langs, "per_model": per_model,
            "has_subjects": bool(subject_path),
            "difficulty_source": "crossfit_rasch" if difficulty is None else "external",
            "n_ids_before_restriction": len(shared_before),
            "dropped_ids": sorted(set(shared_before) - set(shared))}


def _balance_features(dataset):
    """K-1 subject indicator columns (no columns for a single subject)."""
    subj = dataset["subj"]
    k = len(dataset["subjects"])
    return np.eye(k)[subj][:, :-1] if k > 1 else np.zeros((len(subj), 0))


def balanced_contrast(dataset, model, target_pool, weights, point=False):
    """Entropy-balance model's English IDs to target_pool's accuracy (and subject shares)."""
    obj = dataset["per_model"][model]
    eng = obj["eng"]
    target_stats = target_pool.stats(weights)
    a_target = target_stats["accuracy"]
    acc = obj["eng_id_acc"]
    base = weights * (eng.id_n > 0)
    feats = np.column_stack([acc, _balance_features(dataset)])
    targ = np.r_[a_target, dataset["shares"][:-1]] if len(dataset["subjects"]) > 1 else np.r_[a_target]
    p, _ = entropy_balance(np.nan_to_num(feats), base, targ)
    out = {"afr_acc": a_target, "eng_acc_unweighted": eng.stats(weights)["accuracy"],
           "min_attainable_eng_acc": min_attainable_accuracy(
               np.nan_to_num(acc), dataset["subj"], base, dataset["shares"]),
           "feasible": float(p is not None)}
    if p is None:
        out.update({k: float("nan") for k in ("eng_acc_weighted", "afr_auroc", "eng_auroc_w",
                                               "dAUROC", "afr_ece", "eng_ece_w", "dECE",
                                               "ess_share", "max_weight_share", "max_weight_ratio")})
        return out
    row_w = p[eng.id_index] / eng.id_n[eng.id_index]
    afr_row_w = np.asarray(weights, float)[target_pool.id_index]
    au_e = weighted_auroc(eng.c, eng.y, row_w)
    au_a = weighted_auroc(target_pool.c, target_pool.y, afr_row_w)
    ec_e = weighted_ece(eng.c, eng.y, row_w)
    ec_a = weighted_ece(target_pool.c, target_pool.y, afr_row_w)
    n_ids = int(np.count_nonzero(base))
    out.update({"eng_acc_weighted": float(np.dot(row_w, eng.y) / row_w.sum()),
                "afr_auroc": au_a, "eng_auroc_w": au_e, "dAUROC": au_a - au_e,
                "afr_ece": ec_a, "eng_ece_w": ec_e, "dECE": ec_a - ec_e,
                "ess_share": kish_ess(p) / n_ids,
                "max_weight_share": float(p.max()),
                "max_weight_ratio": float(p.max() * n_ids)})
    if point:
        out["subject_shares_weighted"] = [float(p[dataset["subj"] == k].sum())
                                          for k in range(len(dataset["subjects"]))]
    return out


def difficulty_tilt_weights(d_z, base, subj, shares, lam):
    """ID weights base * exp(lam * d_z), renormalised so each subject has its share.
    Returns None if a subject with a positive share has no supported ID."""
    base = np.asarray(base, float)
    z = lam * np.asarray(d_z, float)
    p = base * np.exp(z - z[base > 0].max())
    for k, share in enumerate(shares):
        g = subj == k
        total = p[g].sum()
        if share > 0 and total <= 0:
            return None
        if total > 0:
            p[g] *= share / total
    return p / p.sum()


def difficulty_tilted_contrast(dataset, model, target_pool, weights, lam_max=TILT_LAMBDA_MAX):
    """Tilt the English reference toward harder (or easier) IDs by cross-fitted
    difficulty alone until its accuracy equals target_pool's accuracy."""
    obj = dataset["per_model"][model]
    eng = obj["eng"]
    a_target = target_pool.stats(weights)["accuracy"]
    base = np.asarray(weights, float) * (eng.id_n > 0)
    subj, shares = dataset["subj"], dataset["shares"]

    def eng_rows(lam):
        p = difficulty_tilt_weights(obj["diff_z"], base, subj, shares, lam)
        return None if p is None else (p, p[eng.id_index] / eng.id_n[eng.id_index])

    def gap(lam):
        _, rw = eng_rows(lam)
        return float(np.dot(rw, eng.y) / rw.sum()) - a_target

    nan_keys = ("lambda", "eng_acc_weighted", "eng_auroc_w", "afr_auroc", "dAUROC",
                "eng_ece_w", "afr_ece", "dECE", "ess_share", "max_weight_ratio")
    out = {"afr_acc": a_target, "feasible": 0.0, **{k: float("nan") for k in nan_keys}}
    if eng_rows(0.0) is None:
        return out
    lo, hi = gap(-lam_max), gap(lam_max)
    if not (lo >= 0 >= hi or lo <= 0 <= hi):
        return out
    lam = brentq(gap, -lam_max, lam_max, xtol=1e-10)
    p, rw = eng_rows(lam)
    afr_row_w = np.asarray(weights, float)[target_pool.id_index]
    au_e = weighted_auroc(eng.c, eng.y, rw)
    au_a = weighted_auroc(target_pool.c, target_pool.y, afr_row_w)
    ec_e = weighted_ece(eng.c, eng.y, rw)
    ec_a = weighted_ece(target_pool.c, target_pool.y, afr_row_w)
    n_ids = int(np.count_nonzero(base))
    out.update({"feasible": 1.0, "lambda": float(lam),
                "eng_acc_weighted": float(np.dot(rw, eng.y) / rw.sum()),
                "eng_auroc_w": au_e, "afr_auroc": au_a, "dAUROC": au_a - au_e,
                "eng_ece_w": ec_e, "afr_ece": ec_a, "dECE": ec_a - ec_e,
                "ess_share": kish_ess(p) / n_ids, "max_weight_ratio": float(p.max() * n_ids)})
    return out


def _auroc_with_pairs(pool, w):
    """(AUROC, number of correct-incorrect pairs) for ID weights w."""
    st = pool.stats(w)
    n = float(np.dot(np.asarray(w, float), pool.id_n))
    if not n:
        return float("nan"), 0.0
    npos = st["accuracy"] * n
    return st["auroc"], npos * (n - npos)


def covariate_adjusted_auroc(eng, afr, strata, weights, n_strata=N_DECILES):
    """Covariate-adjusted AUROC contrasts (African minus English; Janes and Pepe 2009).

    Returns the equal-weight primary, English- and African-pair-weighted common-weight
    versions, the own-pair-weighted (stratified Mann-Whitney) version, each side's
    equal-weight adjusted AUROC, and the number of strata defined on both sides.
    """
    W = np.asarray(weights, float)
    e_au, e_pr, a_au, a_pr = [], [], [], []
    for k in range(n_strata):
        ws = W * (strata == k)
        ea, ep = _auroc_with_pairs(eng, ws)
        aa, ap = _auroc_with_pairs(afr, ws)
        e_au.append(ea)
        e_pr.append(ep)
        a_au.append(aa)
        a_pr.append(ap)
    e_au, e_pr, a_au, a_pr = map(np.asarray, (e_au, e_pr, a_au, a_pr))
    both = np.isfinite(e_au) & np.isfinite(a_au)
    out = {"n_strata_both": float(both.sum())}

    def own(au, pr):
        ok = np.isfinite(au) & (pr > 0)
        return float(np.dot(au[ok], pr[ok]) / pr[ok].sum()) if ok.any() else float("nan")

    out["eng_own"], out["afr_own"] = own(e_au, e_pr), own(a_au, a_pr)
    out["dAUROC_own"] = out["afr_own"] - out["eng_own"]
    if not both.any():
        for k in ("eng_eqw", "afr_eqw", "dAUROC_eqw", "dAUROC_engw", "dAUROC_afrw"):
            out[k] = float("nan")
        return out
    d = a_au[both] - e_au[both]
    out["eng_eqw"] = float(e_au[both].mean())
    out["afr_eqw"] = float(a_au[both].mean())
    out["dAUROC_eqw"] = float(d.mean())
    out["dAUROC_engw"] = float(np.dot(d, e_pr[both]) / e_pr[both].sum())
    out["dAUROC_afrw"] = float(np.dot(d, a_pr[both]) / a_pr[both].sum())
    return out


def draw_weights(dataset, rng):
    """Per-ID bootstrap counts and draw order (identity when ``rng`` is None).

    IDs are resampled within subject, so all rotations and language copies of an ID move
    together, and the same draw is used for every model and language.
    """
    if rng is None:
        order = np.arange(len(dataset["ids"]))
    else:
        parts = [rng.choice(idx, len(idx), replace=True) for idx in dataset["groups"].values()]
        order = rng.permutation(np.concatenate(parts))
    return np.bincount(order, minlength=len(dataset["ids"])), order


def evaluate(dataset, seed=None, point=False, with_r2=True):
    """All per-model statistics for one bootstrap replicate (or the point estimate).

    Difficulties are fixed across replicates; quantile thresholds, the hard-tail selection
    and the balancing and tilt weights are re-fitted inside each one.
    """
    rng = None if point else np.random.default_rng(seed)
    W, order = draw_weights(dataset, rng)
    out = {}
    nsub = len(dataset["subjects"])
    for m in dataset["models"]:
        obj = dataset["per_model"][m]
        eng, afr, diff = obj["eng"], obj["afr"], obj["diff"]
        a_full, e_full = afr.stats(W), eng.stats(W)
        lang_full = {lang: pool.stats(W) for lang, pool in obj["langs"].items()}
        out[f"{m}|full|afr_acc"] = a_full["accuracy"]
        out[f"{m}|full|eng_acc"] = e_full["accuracy"]
        out[f"{m}|full|afr_auroc"] = a_full["auroc"]
        out[f"{m}|full|eng_auroc"] = e_full["auroc"]
        # English restricted to IDs at or above the q-th difficulty quantile
        for q in QS:
            thr = weighted_quantile_threshold(diff, W, q)
            sel = diff >= thr
            ws = W * sel
            e_sel, a_sel = eng.stats(ws), afr.stats(ws)
            k = f"{m}|R1|q={q:.1f}"
            out[f"{k}|dAUROC"] = a_full["auroc"] - e_sel["auroc"]
            out[f"{k}|dECE"] = a_full["ece"] - e_sel["ece"]
            out[f"{k}|dAUROC_paired"] = a_sel["auroc"] - e_sel["auroc"]
            out[f"{k}|dECE_paired"] = a_sel["ece"] - e_sel["ece"]
            out[f"{k}|eng_acc"] = e_sel["accuracy"]
            out[f"{k}|afr_acc"] = a_full["accuracy"]
            out[f"{k}|afr_acc_paired"] = a_sel["accuracy"]
            out[f"{k}|eng_auroc"] = e_sel["auroc"]
            out[f"{k}|afr_auroc_paired"] = a_sel["auroc"]
            out[f"{k}|n_ids"] = float(np.count_nonzero(ws))
            for s_idx, s in enumerate(dataset["subjects"]):
                if nsub > 1:
                    out[f"{k}|share_{s}"] = float(ws[dataset["subj"] == s_idx].sum() / ws.sum())
            # per-language cells, equal weight per model x language
            cell_d, cell_dp, cell_e, cell_ep = [], [], [], []
            for lang, pool in obj["langs"].items():
                ls = pool.stats(ws)
                cell_d.append(lang_full[lang]["auroc"] - e_sel["auroc"])
                cell_dp.append(ls["auroc"] - e_sel["auroc"])
                cell_e.append(lang_full[lang]["ece"] - e_sel["ece"])
                cell_ep.append(ls["ece"] - e_sel["ece"])
            out[f"{k}|cell_dAUROC"] = float(np.mean(cell_d))
            out[f"{k}|cell_dAUROC_paired"] = float(np.mean(cell_dp))
            out[f"{k}|cell_dECE"] = float(np.mean(cell_e))
            out[f"{k}|cell_dECE_paired"] = float(np.mean(cell_ep))
        # difficulty quintiles
        for s in range(N_QUINTILES):
            ws = W * (obj["strata"] == s)
            e_s, a_s = eng.stats(ws), afr.stats(ws)
            k = f"{m}|R3|Q{s + 1}"
            out[f"{k}|dAUROC_paired"] = a_s["auroc"] - e_s["auroc"]
            out[f"{k}|afr_auroc"] = a_s["auroc"]
            out[f"{k}|eng_auroc"] = e_s["auroc"]
            out[f"{k}|afr_acc"] = a_s["accuracy"]
            out[f"{k}|eng_acc"] = e_s["accuracy"]
            out[f"{k}|n_ids"] = float(np.count_nonzero(ws))
        for key, value in covariate_adjusted_auroc(eng, afr, obj["deciles"], W).items():
            out[f"{m}|AROC|{key}"] = value
        # adaptive hard tail
        selected, _ = obj["selector"].adaptive(order)
        e_ht, a_ht = eng.stats(selected), afr.stats(selected)
        out[f"{m}|hardtail|dAUROC"] = a_full["auroc"] - e_ht["auroc"]
        out[f"{m}|hardtail|dECE"] = a_full["ece"] - e_ht["ece"]
        out[f"{m}|hardtail|dAUROC_paired"] = a_ht["auroc"] - e_ht["auroc"]
        out[f"{m}|hardtail|eng_acc"] = e_ht["accuracy"]
        out[f"{m}|hardtail|n_ids"] = float(np.count_nonzero(selected))
        # Murphy decomposition
        mur = {"afr": pool_murphy(afr, W), "eng_full": pool_murphy(eng, W),
               "eng_hardtail": pool_murphy(eng, selected)}
        for pool_name, d in mur.items():
            for term in ("reliability", "resolution", "uncertainty", "resolution_share",
                         "binned_brier", "brier"):
                out[f"{m}|R4|{pool_name}|{term}"] = d[term]
        for ref in ("eng_full", "eng_hardtail"):
            for term in ("reliability", "resolution", "uncertainty", "resolution_share"):
                out[f"{m}|R4|afr-{ref}|{term}"] = mur["afr"][term] - mur[ref][term]
        out[f"{m}|R4|gapchange|resolution_share"] = (
            out[f"{m}|R4|afr-eng_hardtail|resolution_share"]
            - out[f"{m}|R4|afr-eng_full|resolution_share"])
        out[f"{m}|R4|abs_gapchange|resolution_share"] = (
            abs(out[f"{m}|R4|afr-eng_hardtail|resolution_share"])
            - abs(out[f"{m}|R4|afr-eng_full|resolution_share"]))
        # accuracy-matched references: difficulty tilt and entropy balancing
        if with_r2:
            r = difficulty_tilted_contrast(dataset, m, afr, W)
            for key, value in r.items():
                out[f"{m}|R2tilt|{key}"] = value
            r = balanced_contrast(dataset, m, afr, W)
            for key, value in r.items():
                out[f"{m}|R2pool|{key}"] = value
            for lang, pool in obj["langs"].items():
                r = balanced_contrast(dataset, m, pool, W)
                for key, value in r.items():
                    out[f"{m}|R2cell|{lang}|{key}"] = value
    return out


def pooled(values, dataset, r2_cells):
    """Means over models (NaN propagates) and the balanced-cell mean over point-feasible cells."""
    models = dataset["models"]
    suffixes = sorted({k.split("|", 1)[1] for k in values if k.split("|", 1)[0] in models
                       and "|R2cell|" not in k})
    out = {}
    for suf in suffixes:
        vals = [values.get(f"{m}|{suf}", float("nan")) for m in models]
        out[f"ALL|{suf}"] = float(np.mean(vals))
    for metric in ("dAUROC", "dECE", "afr_acc", "eng_acc_weighted", "eng_auroc_w", "afr_auroc"):
        vals = [values.get(f"{m}|R2cell|{lang}|{metric}", float("nan")) for m, lang in r2_cells]
        out[f"ALL|R2cell|{metric}"] = float(np.mean(vals)) if vals else float("nan")
        for m in models:
            mv = [values.get(f"{m}|R2cell|{lang}|{metric}", float("nan"))
                  for mm, lang in r2_cells if mm == m]
            out[f"{m}|R2cellmean|{metric}"] = float(np.mean(mv)) if mv else float("nan")
    out["ALL|R2cell|n_cells"] = float(len(r2_cells))
    return out


def read_estimates(tdir):
    est = {}
    with (Path(tdir) / "estimates.csv").open() as f:
        for r in csv.DictReader(f):
            est[r["key"]] = {k: (float(r[k]) if k != "key" else r[k]) for k in r}
    return est


_BOOT_CACHE = {}


def boot_columns(tdir, keys):
    path = str(Path(tdir) / "bootstrap.npz")
    if path not in _BOOT_CACHE:
        data = np.load(path)
        _BOOT_CACHE[path] = (data["values"], {c: j for j, c in enumerate(data["columns"])})
    values, index = _BOOT_CACHE[path]
    return {k: values[:, index[k]] for k in keys}


def r3_defined_model_means(tdir, est, models):
    """Per quintile: mean over the models whose paired AUROC contrast is defined at the
    point estimate (e.g. a model answering every easiest-quintile English item correctly
    has no English AUROC there). A replicate in which any of those models is undefined is
    dropped; the count is reported."""
    out = {}
    for s in range(1, N_QUINTILES + 1):
        keep = [m for m in models if np.isfinite(est[f"{m}|R3|Q{s}|dAUROC_paired"]["point"])]
        cols = boot_columns(tdir, [f"{m}|R3|Q{s}|dAUROC_paired" for m in keep])
        mat = np.column_stack([cols[f"{m}|R3|Q{s}|dAUROC_paired"] for m in keep])
        reps = mat.mean(axis=1)
        valid = reps[np.isfinite(reps)]
        point = float(np.mean([est[f"{m}|R3|Q{s}|dAUROC_paired"]["point"] for m in keep]))
        lo, hi = np.quantile(valid, [0.025, 0.975])
        extra = {}
        for metric in ("eng_auroc", "afr_auroc", "eng_acc", "afr_acc"):
            extra[metric] = float(np.mean([est[f"{m}|R3|Q{s}|{metric}"]["point"] for m in keep]))
        out[s] = {"n_models": len(keep), "point": point, "lo95": float(lo), "hi95": float(hi),
                  "valid": int(len(valid)), "requested": int(len(reps)), **extra}
    return out


def _ci(est, key, digits=3):
    e = est.get(key)
    if e is None or not np.isfinite(e["point"]):
        return "n/a"
    note = "" if e["valid"] == e["requested"] else f" ({int(e['valid'])}/{int(e['requested'])})"
    return f"{e['point']:+.{digits}f} [{e['lo95']:+.{digits}f}, {e['hi95']:+.{digits}f}]{note}"


def _pt(est, key, fmt="{:.3f}"):
    e = est.get(key)
    return fmt.format(e["point"]) if e is not None and np.isfinite(e["point"]) else "n/a"


def write_task_report(tdir, label):
    tdir = Path(tdir)
    est = read_estimates(tdir)
    prov = json.loads((tdir / "provenance.json").read_text())
    models = prov["models"]
    subjects = prov["subjects"] if len(prov["subjects"]) > 1 else []
    L = [f"# {label}: reference-set sensitivity", "",
         f"Input `{prov['input']}`; "
         f"{len(models)} models; {prov['n_common_ids']} question IDs shared by every model "
         f"in English and the African pool; {len(prov['languages'])} African languages; "
         f"B={prov['n_boot']} question-ID bootstrap replicates (seed {prov['seed']}"
         + (", stratified by subject" if subjects else "") + ").",
         "Brackets: 95% percentile intervals. A count in parentheses is valid/requested "
         "replicates; the interval is then conditional on feasibility. Positive ΔAUROC = "
         "higher African discrimination; positive ΔECE = worse African calibration. "
         "Pooled = equal-weight mean over models of the per-model contrast, with the "
         "African languages pooled row-wise within each model.", ""]
    if prov.get("difficulty_source") == "external":
        L += [f"Difficulty source: external (`{prov['difficulty_csv']}`), the same for every "
              "target model. "
              "Wherever this report says cross-fitted Rasch difficulty or donor accuracy, read "
              "this external difficulty (the hard tail takes the hardest items first).", ""]
    if prov.get("dropped_ids"):
        L += [f"IDs restricted: {prov['n_common_ids']} of {prov['n_ids_before_restriction']} "
              f"shared IDs kept; {len(prov['dropped_ids'])} dropped (no external difficulty or "
              "outside the ID subset).", ""]
    L += ["## Reference-set sensitivity curve", "",
          "Reference = English IDs with cross-fitted Rasch difficulty ≥ the q-th quantile "
          "(ties included, so a large block of donor-solved items makes q=0.1 identical to "
          "q=0 for some models). Unpaired: African on all IDs; paired: African on the same IDs.",
          "", "|q|IDs (mean)|Eng acc|Afr acc (all)|Afr acc (paired)|ΔAUROC|ΔAUROC paired|ΔECE|ΔECE paired|",
          "|---|---|---|---|---|---|---|---|---|"]
    for q in QS:
        k = f"ALL|R1|q={q:.1f}"
        L.append(f"|{q:.1f}|{_pt(est, k + '|n_ids', '{:.1f}')}|{_pt(est, k + '|eng_acc')}|"
                 f"{_pt(est, k + '|afr_acc')}|{_pt(est, k + '|afr_acc_paired')}|"
                 f"{_ci(est, k + '|dAUROC')}|{_ci(est, k + '|dAUROC_paired')}|"
                 f"{_ci(est, k + '|dECE')}|{_ci(est, k + '|dECE_paired')}|")
    if subjects:
        L += ["", "Subject shares of the English reference set (mean over models):", "",
              "|q|" + "|".join(subjects) + "|", "|---|" + "---|" * len(subjects)]
        for q in QS:
            L.append(f"|{q:.1f}|" + "|".join(_pt(est, f"ALL|R1|q={q:.1f}|share_{s}")
                                             for s in subjects) + "|")
        L.append(f"|benchmark|" + "|".join(f"{v:.3f}" for v in prov["benchmark_subject_shares"]) + "|")
    L += ["", "Secondary: equal weight per model × language cell (each language its own "
          "African pool):", "", "|q|ΔAUROC|ΔAUROC paired|ΔECE|ΔECE paired|", "|---|---|---|---|---|"]
    for q in QS:
        k = f"ALL|R1|q={q:.1f}"
        L.append(f"|{q:.1f}|{_ci(est, k + '|cell_dAUROC')}|{_ci(est, k + '|cell_dAUROC_paired')}|"
                 f"{_ci(est, k + '|cell_dECE')}|{_ci(est, k + '|cell_dECE_paired')}|")
    L += ["", "Per-model ΔAUROC(q), unpaired / paired (point estimates; intervals in estimates.csv):", "",
          "|Model|" + "|".join(f"{q:.1f}" for q in QS) + "|", "|---|" + "---|" * len(QS)]
    for m in models:
        L.append(f"|{m}|" + "|".join(
            f"{est[f'{m}|R1|q={q:.1f}|dAUROC']['point']:+.2f} / "
            f"{est[f'{m}|R1|q={q:.1f}|dAUROC_paired']['point']:+.2f}" for q in QS) + "|")
    L += ["", "Adaptive hard tail: "
          f"ΔAUROC {_ci(est, 'ALL|hardtail|dAUROC')}, same-ID paired "
          f"{_ci(est, 'ALL|hardtail|dAUROC_paired')}, ΔECE {_ci(est, 'ALL|hardtail|dECE')}, "
          f"English accuracy {_pt(est, 'ALL|hardtail|eng_acc')} vs African "
          f"{_pt(est, 'ALL|full|afr_acc')}, mean {_pt(est, 'ALL|hardtail|n_ids', '{:.1f}')} IDs.",
          ""]
    cells = list(csv.DictReader((tdir / "r2_cells.csv").open()))
    lang_cells = [c for c in cells if c["lang"] != "POOLED"]
    feas = [c for c in lang_cells if c["feasible"] == "1.0"]
    low = [c for c in lang_cells if float(c["afr_acc"]) < 0.40]
    low_feas = [c for c in low if c["feasible"] == "1.0"]
    L += ["## Accuracy-balanced English reference", "",
          "Entropy-balancing ID weights on the target model's own per-ID English accuracy "
          "(rotations share their ID's weight), matching the African accuracy"
          + (" and the benchmark subject shares" if subjects else "") + "; re-fitted in every replicate. Both sides use inverted-CDF weighted equal-mass "
          "bins for ECE.", "",
          f"Model × language cells: {len(lang_cells)}; feasible at the point estimate: {len(feas)}; "
          f"infeasible: {len(lang_cells) - len(feas)}.",
          f"Cells with African accuracy < 0.40: {len(low)}; feasible {len(low_feas)}; of those, "
          f"ESS < 30% of the English pool in {sum(float(c['ess_share']) < 0.30 for c in low_feas)}; "
          f"median ESS share {np.median([float(c['ess_share']) for c in low_feas]) if low_feas else float('nan'):.3f}, "
          f"range [{min((float(c['ess_share']) for c in low_feas), default=float('nan')):.3f}, "
          f"{max((float(c['ess_share']) for c in low_feas), default=float('nan')):.3f}].",
          "", f"Pooled over feasible cells (equal weight): ΔAUROC {_ci(est, 'ALL|R2cell|dAUROC')}; "
          f"ΔECE {_ci(est, 'ALL|R2cell|dECE')}; weighted English AUROC "
          f"{_pt(est, 'ALL|R2cell|eng_auroc_w')} vs African {_pt(est, 'ALL|R2cell|afr_auroc')}.",
          f"Against each model's pooled African accuracy: ΔAUROC {_ci(est, 'ALL|R2pool|dAUROC')}; "
          f"ΔECE {_ci(est, 'ALL|R2pool|dECE')}.", "",
          "|Model|Afr acc|Eng acc (unweighted)|ESS share|Max weight (× uniform)|ΔAUROC pooled target|ΔAUROC cell mean|",
          "|---|---|---|---|---|---|---|"]
    for m in models:
        c = next(x for x in cells if x["model"] == m and x["lang"] == "POOLED")
        L.append(f"|{m}|{float(c['afr_acc']):.3f}|{float(c['eng_acc_unweighted']):.3f}|"
                 f"{float(c['ess_share']):.3f}|{float(c['max_weight_ratio']):.1f}|"
                 f"{_ci(est, f'{m}|R2pool|dAUROC')}|{_ci(est, f'{m}|R2cellmean|dAUROC')}|")
    infeas = [c for c in lang_cells if c["feasible"] != "1.0"]
    if infeas:
        L += ["", "Infeasible cells (target below the attainable accuracy): " + "; ".join(
            f"{c['model']}/{c['lang']} (target {float(c['afr_acc']):.3f}, attainable ≥ "
            f"{float(c['min_attainable_eng_acc']):.3f})" for c in infeas)]
    L.append("")
    L += ["## Difficulty-tilted English reference at matched accuracy", "",
          "ID weights ∝ exp(λ · standardised cross-fitted Rasch difficulty), renormalised to "
          "the benchmark subject shares" if subjects else
          "ID weights ∝ exp(λ · standardised cross-fitted Rasch difficulty)",
          "", "λ is solved per model (and re-solved in every replicate) so the weighted "
          "English accuracy equals the model's pooled African accuracy. A replicate in which "
          "any model is infeasible is dropped from the pooled interval.", "",
          f"Pooled over models: ΔAUROC {_ci(est, 'ALL|R2tilt|dAUROC')}; ΔECE "
          f"{_ci(est, 'ALL|R2tilt|dECE')}; weighted English AUROC "
          f"{_pt(est, 'ALL|R2tilt|eng_auroc_w')} vs African {_pt(est, 'ALL|R2tilt|afr_auroc')}; "
          f"adaptive hard tail {_ci(est, 'ALL|hardtail|dAUROC')}.", "",
          "|Model|Afr acc|Eng acc (weighted)|λ|ESS share|Max weight (× uniform)|Eng AUROC (weighted)|ΔAUROC|ΔECE|",
          "|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        k = f"{m}|R2tilt"
        L.append(f"|{m}|{_pt(est, k + '|afr_acc')}|{_pt(est, k + '|eng_acc_weighted')}|"
                 f"{_pt(est, k + '|lambda', '{:.2f}')}|{_pt(est, k + '|ess_share')}|"
                 f"{_pt(est, k + '|max_weight_ratio', '{:.1f}')}|{_pt(est, k + '|eng_auroc_w')}|"
                 f"{_ci(est, k + '|dAUROC')}|{_ci(est, k + '|dECE')}|")
    L.append("")
    L += ["## Covariate-adjusted AUROC (equal difficulty)", "",
          "Per model: AUROC within deciles of the cross-fitted Rasch difficulty (equal-size, "
          "seeded tie-break) on each side, then combined. All items kept, no cut-off. "
          "Primary: equal weight per decile, so both sides are standardised to the same "
          "items (deciles where either side's AUROC is undefined are dropped). For "
          f"reference, unadjusted: African {_pt(est, 'ALL|full|afr_auroc')}, English "
          f"{_pt(est, 'ALL|full|eng_auroc')}, ΔAUROC {_ci(est, 'ALL|R1|q=0.0|dAUROC')}.", "",
          "|Decile weighting|English AUROC|African AUROC|ΔAUROC (Afr − Eng)|",
          "|---|---|---|---|",
          f"|Equal per decile (primary)|{_pt(est, 'ALL|AROC|eng_eqw')}|{_pt(est, 'ALL|AROC|afr_eqw')}|"
          f"{_ci(est, 'ALL|AROC|dAUROC_eqw')}|",
          f"|English pair counts (common)|–|–|{_ci(est, 'ALL|AROC|dAUROC_engw')}|",
          f"|African pair counts (common)|–|–|{_ci(est, 'ALL|AROC|dAUROC_afrw')}|",
          f"|Each side's own pair counts (not common)|{_pt(est, 'ALL|AROC|eng_own')}|"
          f"{_pt(est, 'ALL|AROC|afr_own')}|{_ci(est, 'ALL|AROC|dAUROC_own')}|", "",
          f"Deciles defined on both sides (mean over models): {_pt(est, 'ALL|AROC|n_strata_both', '{:.1f}')} of {N_DECILES}.",
          "", "Per model (equal weight per decile): " + "; ".join(
              f"{m} {_ci(est, f'{m}|AROC|dAUROC_eqw')}" for m in models), ""]
    L += ["## Paired difficulty quintiles", "",
          "Quintiles of the target model's cross-fitted English Rasch difficulty (Q1 easiest; "
          "equal-size, seeded tie-break). Same IDs on both sides; accuracy is not matched.", "",
          "|Quintile|IDs|Eng acc|Afr acc|Eng AUROC|Afr AUROC|ΔAUROC (Afr − Eng)|",
          "|---|---|---|---|---|---|---|"]
    for s in range(1, N_QUINTILES + 1):
        k = f"ALL|R3|Q{s}"
        L.append(f"|Q{s}|{_pt(est, k + '|n_ids', '{:.1f}')}|{_pt(est, k + '|eng_acc')}|"
                 f"{_pt(est, k + '|afr_acc')}|{_pt(est, k + '|eng_auroc')}|"
                 f"{_pt(est, k + '|afr_auroc')}|{_ci(est, k + '|dAUROC_paired')}|")
    L += ["", "Models with a defined English AUROC in the quintile (a model that answers every "
          "English item in a stratum correctly has none; replicates where any of these models "
          "is undefined are dropped):", "",
          "|Quintile|Models|Eng acc|Afr acc|Eng AUROC|Afr AUROC|ΔAUROC (Afr − Eng)|",
          "|---|---|---|---|---|---|---|"]
    for s, v in r3_defined_model_means(tdir, est, models).items():
        note = "" if v["valid"] == v["requested"] else f" ({v['valid']}/{v['requested']})"
        L.append(f"|Q{s}|{v['n_models']}|{v['eng_acc']:.3f}|{v['afr_acc']:.3f}|"
                 f"{v['eng_auroc']:.3f}|{v['afr_auroc']:.3f}|{v['point']:+.3f} "
                 f"[{v['lo95']:+.3f}, {v['hi95']:+.3f}]{note}|")
    L.append("")
    L += ["## Murphy decomposition of the Brier score", "",
          "Binned Brier = reliability − resolution + uncertainty, 15 equal-mass bins (as the "
          "adaptive ECE). Resolution share = resolution / uncertainty.", "",
          "|Pool|Reliability|Resolution|Uncertainty|Resolution share|Binned Brier|Brier|",
          "|---|---|---|---|---|---|---|"]
    for pool, name in (("afr", "African (pooled)"), ("eng_full", "English, full"),
                       ("eng_hardtail", "English, hard tail")):
        k = f"ALL|R4|{pool}"
        L.append(f"|{name}|" + "|".join(_ci(est, f"{k}|{t}") for t in
                 ("reliability", "resolution", "uncertainty", "resolution_share",
                  "binned_brier", "brier")) + "|")
    L += ["", "|Contrast (African − English)|Reliability|Resolution|Uncertainty|Resolution share|",
          "|---|---|---|---|---|"]
    for ref, name in (("eng_full", "vs full English"), ("eng_hardtail", "vs hard-tail English")):
        L.append(f"|{name}|" + "|".join(_ci(est, f"ALL|R4|afr-{ref}|{t}") for t in
                 ("reliability", "resolution", "uncertainty", "resolution_share")) + "|")
    L += ["", "Basic (reverse-percentile) intervals, 2·point − percentile:", "", "|Contrast (African − English)|Reliability|Resolution|Resolution share|",
          "|---|---|---|---|"]
    for ref, name in (("eng_full", "vs full English"), ("eng_hardtail", "vs hard-tail English")):
        cells_txt = []
        for t in ("reliability", "resolution", "resolution_share"):
            e = est[f"ALL|R4|afr-{ref}|{t}"]
            cells_txt.append(f"{e['point']:+.3f} [{2 * e['point'] - e['hi95']:+.3f}, "
                             f"{2 * e['point'] - e['lo95']:+.3f}]")
        L.append(f"|{name}|" + "|".join(cells_txt) + "|")
    e = est["ALL|R4|abs_gapchange|resolution_share"]
    L += ["", f"Basic interval for |hard-tail gap| − |full gap| in resolution share: "
          f"{e['point']:+.3f} [{2 * e['point'] - e['hi95']:+.3f}, {2 * e['point'] - e['lo95']:+.3f}]."]
    L += ["", f"Hard-tail gap minus full gap in resolution share: "
          f"{_ci(est, 'ALL|R4|gapchange|resolution_share')}; |hard-tail gap| − |full gap|: "
          f"{_ci(est, 'ALL|R4|abs_gapchange|resolution_share')}."]
    r4 = list(csv.DictReader((tdir / "r4_cells.csv").open()))
    eng_full = {r["model"]: r for r in r4 if r["pool"] == "eng_full"}
    lang_rows = [r for r in r4 if r["pool"] not in ("eng_full", "eng_hardtail", "afr_pooled")]
    worse_rel = sum(float(r["reliability"]) > float(eng_full[r["model"]]["reliability"]) for r in lang_rows)
    lower_rs = sum(float(r["resolution_share"]) < float(eng_full[r["model"]]["resolution_share"])
                   for r in lang_rows if np.isfinite(float(r["resolution_share"])))
    L += ["", f"Model × language cells (point): African reliability above the same model's "
          f"full-English reliability in {worse_rel}/{len(lang_rows)}; resolution share below "
          f"English in {lower_rs}/{len(lang_rows)}.", ""]
    (tdir / "report.md").write_text("\n".join(L) + "\n")


_WORK = None


def _init_worker(configs):
    global _WORK
    _WORK = [load_dataset(**c) for c in configs]


def _run(seed):
    return [evaluate(d, seed=seed) for d in _WORK]


def summarise(point, boot_rows):
    keys = list(point)
    mat = np.array([[b.get(k, np.nan) for k in keys] for b in boot_rows], float)
    rows = []
    for j, k in enumerate(keys):
        col = mat[:, j] if len(boot_rows) else np.array([])
        valid = col[np.isfinite(col)]
        lo, hi = (np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan))
        rows.append({"key": k, "point": point[k], "lo95": float(lo), "hi95": float(hi),
                     "valid": int(len(valid)), "requested": int(len(boot_rows))})
    return rows, mat, keys


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", default="afrimmlu_tp,afrixnli_tp,afrimmlu_verb,afrixnli_verb")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261106)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results/analysis/reference_set")
    ap.add_argument("--models", default="all",
                    help="model set: " + ", ".join(MODEL_SETS) + ", or a comma-separated list")
    ap.add_argument("--difficulty-csv", default=None,
                    help="external per-ID difficulty (columns id, difficulty; larger = harder) "
                         "used for every target model in place of the cross-fitted Rasch "
                         "difficulty and donor accuracy; IDs without a value are dropped")
    args = ap.parse_args(argv)
    start = time.monotonic()
    out_root = Path(args.out)
    for task in args.tasks.split(","):
        cfg = {"task": task, **TASKS[task], "models": args.models}
        if args.models != "all":
            cfg["label"] = f"{cfg['label']} [models: {args.models}]"
        if args.difficulty_csv:
            cfg["difficulty"] = load_difficulty_csv(args.difficulty_csv)
            cfg["label"] = f"{cfg['label']} [difficulty: {Path(args.difficulty_csv).name}]"
        dataset = load_dataset(**cfg)
        point = evaluate(dataset, point=True)
        r2_cells = [(m, lang) for m in dataset["models"] for lang in dataset["per_model"][m]["langs"]
                    if point.get(f"{m}|R2cell|{lang}|feasible") == 1.0]
        point.update(pooled(point, dataset, r2_cells))
        print(f"[{task}] loaded + point in {time.monotonic() - start:.1f}s; "
              f"{len(dataset['models'])} models, {len(dataset['ids'])} IDs", flush=True)
        seeds = [int(s.generate_state(1)[0])
                 for s in np.random.SeedSequence([args.seed, list(TASKS).index(task)]).spawn(args.n_boot)]
        boot = []
        if args.n_boot:
            if args.workers == 1:
                global _WORK
                _WORK = [dataset]
                it = map(_run, seeds)
                pool = None
            else:
                pool = mp.get_context("spawn").Pool(args.workers, initializer=_init_worker,
                                                    initargs=([cfg],))
                it = pool.imap(_run, seeds, chunksize=4)
            try:
                for i, res in enumerate(it):
                    v = res[0]
                    v.update(pooled(v, dataset, r2_cells))
                    boot.append(v)
                    if (i + 1) % 200 == 0:
                        print(f"[{task}] bootstrap {i + 1}/{args.n_boot} "
                              f"elapsed={time.monotonic() - start:.0f}s", flush=True)
            finally:
                if pool:
                    pool.close()
                    pool.join()
        rows, mat, keys = summarise(point, boot)
        tdir = out_root / task
        tdir.mkdir(parents=True, exist_ok=True)
        with (tdir / "estimates.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        np.savez_compressed(tdir / "bootstrap.npz", values=mat, columns=np.array(keys))
        with (tdir / "rasch_difficulty.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["target_model", "id", "subject", "rasch_b", "donor_accuracy", "quintile"]
                       if dataset["difficulty_source"] == "crossfit_rasch" else
                       ["target_model", "id", "subject", "external_difficulty",
                        "donor_score", "quintile"])
            for m in dataset["models"]:
                obj = dataset["per_model"][m]
                for j, i in enumerate(dataset["ids"]):
                    w.writerow([m, i, dataset["subjects"][dataset["subj"][j]],
                                f"{obj['diff'][j]:.6f}", f"{obj['donor'][j]:.6f}",
                                int(obj["strata"][j]) + 1])
        by_key = {r["key"]: r for r in rows}
        r2_detail = []
        for m in dataset["models"]:
            for lang in ["POOLED"] + list(dataset["per_model"][m]["langs"]):
                pool = (dataset["per_model"][m]["afr"] if lang == "POOLED"
                        else dataset["per_model"][m]["langs"][lang])
                d = balanced_contrast(dataset, m, pool, np.ones(len(dataset["ids"]), int),
                                      point=True)
                shares = d.pop("subject_shares_weighted", None)
                rec = {"model": m, "lang": lang, **d}
                if shares is not None and len(dataset["subjects"]) > 1:
                    rec.update({f"share_{s}": v for s, v in zip(dataset["subjects"], shares)})
                if lang != "POOLED":
                    e = by_key[f"{m}|R2cell|{lang}|dAUROC"]
                    rec["dAUROC_lo95"], rec["dAUROC_hi95"] = e["lo95"], e["hi95"]
                    rec["boot_feasible"] = e["valid"]
                r2_detail.append(rec)
        fields = list(dict.fromkeys(k for r in r2_detail for k in r))
        with (tdir / "r2_cells.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(r2_detail)
        r4_detail = []
        for m in dataset["models"]:
            obj = dataset["per_model"][m]
            ones = np.ones(len(dataset["ids"]), int)
            sel, _ = obj["selector"].adaptive(np.arange(len(dataset["ids"])))
            pools = {"eng_full": (obj["eng"], ones), "eng_hardtail": (obj["eng"], sel),
                     "afr_pooled": (obj["afr"], ones),
                     **{lang: (p, ones) for lang, p in obj["langs"].items()}}
            for name, (p, wts) in pools.items():
                d = pool_murphy(p, wts)
                r4_detail.append({"model": m, "pool": name, **d,
                                  "accuracy": float(np.dot(wts[p.id_index], p.y) / wts[p.id_index].sum())})
        with (tdir / "r4_cells.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(r4_detail[0]))
            w.writeheader()
            w.writerows(r4_detail)
        meta = {"task": task, "label": cfg["label"], "input": cfg["path"],
                "subject_path": cfg["subject_path"],
                "models": dataset["models"], "model_set": args.models,
                "n_common_ids": len(dataset["ids"]),
                "languages": dataset["langs"], "subjects": dataset["subjects"],
                "benchmark_subject_shares": dataset["shares"].tolist(),
                "n_boot": args.n_boot, "seed": args.seed, "workers": args.workers,
                "r2_point_feasible_cells": len(r2_cells),
                "difficulty_source": dataset["difficulty_source"],
                "difficulty_csv": args.difficulty_csv,
                "n_ids_before_restriction": dataset["n_ids_before_restriction"],
                "dropped_ids": dataset["dropped_ids"]}
        (tdir / "provenance.json").write_text(json.dumps(meta, indent=2))
        write_task_report(tdir, cfg["label"])
        print(f"[{task}] done; elapsed={time.monotonic() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
