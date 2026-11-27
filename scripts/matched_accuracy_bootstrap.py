#!/usr/bin/env python3
"""Id-clustered bootstrap CIs and TOST for the matched-accuracy contrast.

Each model's English is degraded to its African accuracy by keeping the hardest items
(difficulty from the other models); dAUROC and dECE are African minus degraded English.
Question ids are the resampling unit because the rotations and translations of one question
are not independent. English and African share each draw, and the degradation is re-run inside
every replicate. Equivalence (TOST) means the 90% CI lies inside +/-MARGIN; a cell whose
MDE (2.8 * bootstrap SE) exceeds the margin is marked inconclusive.

    python -m scripts.matched_accuracy_bootstrap --csv results/analysis/items_lad10_afrimmlu_tp.csv
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict

import numpy as np

from africal.languages import TIER
from africal.metrics import auroc, debiased_ece, expected_calibration_error


MARGIN = {"auroc": 0.03, "ece": 0.05}


def ece(c, y, debiased=False):
    if debiased:
        return debiased_ece(np.asarray(c, float), np.asarray(y, float), adaptive=True)
    return expected_calibration_error(np.asarray(c, float), np.asarray(y, float), adaptive=True)


def load(path):
    """rows[model]['eng'|'afr'][id] = list of (conf, correct), all African languages pooled.

    `path` may list several comma-separated CSVs; a repeated row must agree and counts once.
    """
    rows = defaultdict(lambda: {"eng": defaultdict(list), "afr": defaultdict(list)})
    paths = path.split(",") if isinstance(path, str) else list(path)
    seen = {}
    for item_path in paths:
        with open(item_path) as f:
            for r in csv.DictReader(f):
                m, lang, i = r["model"], r["lang"], int(r["id"])
                rec = (float(r["conf"]), int(r["correct"]))
                key = (m, lang, i, int(r["rotation"]))
                if key in seen:
                    if seen[key] != rec:
                        raise ValueError(f"Conflicting duplicate item row for {key}")
                    continue
                seen[key] = rec
                if lang == "eng":
                    rows[m]["eng"][i].append(rec)
                elif TIER.get(lang, -1) in (0, 1, 2):
                    rows[m]["afr"][i].append(rec)
    return rows


def crossfit_difficulty(rows, model):
    """d[id] = mean English correctness of all OTHER models on that id (lower = harder)."""
    diff = defaultdict(list)
    for m2 in rows:
        if m2 == model:
            continue
        for i, recs in rows[m2]["eng"].items():
            diff[i].extend(corr for _, corr in recs)
    return {i: float(np.mean(v)) for i, v in diff.items()}


def degrade_english(eng_by_id, sel_ids, difficulty, a_star, min_n=100):
    """Keep the hardest English id-blocks until pooled accuracy reaches a_star.

    sel_ids may repeat (a bootstrap draw); each occurrence contributes its block.
    """
    order = sorted(range(len(sel_ids)), key=lambda k: difficulty.get(sel_ids[k], 1.0))
    c, y = [], []
    for k in order:
        for cf, corr in eng_by_id.get(sel_ids[k], ()):
            c.append(cf)
            y.append(corr)
        if len(y) > min_n and np.mean(y) >= a_star:
            break
    return np.asarray(c, float), np.asarray(y, float)


def pool(by_id, sel_ids):
    c, y = [], []
    for i in sel_ids:
        for cf, corr in by_id.get(i, ()):
            c.append(cf)
            y.append(corr)
    return np.asarray(c, float), np.asarray(y, float)


def make_fold_map(ids, n_folds=5, seed=0):
    """Assign each unique question id to one deterministic, approximately equal fold."""
    unique = np.asarray(sorted(set(ids)), dtype=int)
    shuffled = np.random.default_rng(seed).permutation(unique)
    return {int(item_id): int(pos % n_folds) for pos, item_id in enumerate(shuffled)}


def fit_hard_tail_cutoff(eng_by_id, afr_by_id, train_ids, difficulty, min_n=100):
    """Fit a donor-difficulty cutoff on training ids only.

    Candidate tails take whole tie groups of donor difficulty. The cutoff minimises the
    English/African training-accuracy gap; an exact tie goes to the harder tail.
    """
    _, afr_y = pool(afr_by_id, train_ids)
    if afr_y.size == 0:
        return None
    target = float(afr_y.mean())

    grouped = defaultdict(list)
    for item_id in train_ids:
        grouped[float(difficulty.get(item_id, 1.0))].append(item_id)

    conf, correct = [], []
    candidates = []
    for cutoff in sorted(grouped):
        for item_id in grouped[cutoff]:
            for cf, corr in eng_by_id.get(item_id, ()):
                conf.append(cf)
                correct.append(corr)
        if len(correct) > min_n:
            accuracy = float(np.mean(correct))
            candidates.append((abs(accuracy - target), cutoff, accuracy, len(correct)))
    if not candidates:
        return None
    _, cutoff, accuracy, n_rows = min(candidates, key=lambda value: (value[0], value[1]))
    return {"cutoff": cutoff, "target": target, "eng_acc": accuracy, "n_eng": n_rows}


def select_hard_tail_ids(ids, difficulty, cutoff):
    """Apply a frozen donor-difficulty cutoff without reading target-model outcomes."""
    return [item_id for item_id in ids if float(difficulty.get(item_id, 1.0)) <= cutoff]


def outer_crossfit_selection(eng_by_id, afr_by_id, sel_ids, difficulty, fold_map,
                             n_folds=5, min_n=100):
    """Fit cutoffs out of fold and return the held-out English ids they select."""
    selected, diagnostics = [], []
    for fold in range(n_folds):
        train_ids = [item_id for item_id in sel_ids if fold_map[int(item_id)] != fold]
        test_ids = [item_id for item_id in sel_ids if fold_map[int(item_id)] == fold]
        if not test_ids:
            continue
        fitted = fit_hard_tail_cutoff(
            eng_by_id, afr_by_id, train_ids, difficulty, min_n=min_n
        )
        if fitted is None:
            return None, []
        heldout_selected = select_hard_tail_ids(test_ids, difficulty, fitted["cutoff"])
        if not heldout_selected:
            return None, []
        selected.extend(heldout_selected)
        diagnostics.append({
            "fold": fold,
            "cutoff": fitted["cutoff"],
            "train_target": fitted["target"],
            "train_eng_acc": fitted["eng_acc"],
            "n_test_ids": len(test_ids),
            "n_selected_ids": len(heldout_selected),
        })
    return selected, diagnostics


def select_english(eng_by_id, afr_by_id, sel_ids, difficulty, a_star,
                   selection_mode="adaptive", fold_map=None, n_folds=5):
    """English (conf, correct) selected to match a_star, with fold diagnostics.

    Returns None when an out-of-fold cutoff cannot be fitted.
    """
    if selection_mode == "adaptive":
        ec, ey = degrade_english(eng_by_id, sel_ids, difficulty, a_star)
        return ec, ey, []
    if selection_mode == "outer-crossfit":
        if fold_map is None:
            fold_map = make_fold_map(sel_ids, n_folds=n_folds)
        selected, diagnostics = outer_crossfit_selection(
            eng_by_id, afr_by_id, sel_ids, difficulty, fold_map, n_folds=n_folds
        )
        if selected is None:
            return None
        ec, ey = pool(eng_by_id, selected)
        return ec, ey, diagnostics
    raise ValueError(f"Unknown selection mode: {selection_mode}")


def contrast(eng_by_id, afr_by_id, sel_ids, difficulty, selection_mode="adaptive",
             fold_map=None, n_folds=5, debiased=False):
    """One accuracy-controlled contrast on a given id draw. Returns dict or None."""
    ac, ay = pool(afr_by_id, sel_ids)
    if ay.size == 0 or ay.min() == ay.max():
        return None
    a_star = float(ay.mean())
    selection = select_english(eng_by_id, afr_by_id, sel_ids, difficulty, a_star,
                               selection_mode, fold_map, n_folds)
    if selection is None:
        return None
    ec, ey, diagnostics = selection
    if ey.size == 0 or ey.min() == ey.max():
        return None
    au_afr, au_deg = auroc(ac, ay), auroc(ec, ey)
    ec_afr, ec_deg = ece(ac, ay, debiased), ece(ec, ey, debiased)
    return {
        "a_star": a_star, "eng_deg_acc": float(ey.mean()), "n_eng": int(ey.size),
        "acc_gap": float(ey.mean()) - a_star, "fold_diagnostics": diagnostics,
        "au_afr": au_afr, "au_deg": au_deg,
        "ec_afr": ec_afr, "ec_deg": ec_deg,
        "dAUROC": au_afr - au_deg,
        "dECE": ec_afr - ec_deg,
    }


def tost(samples, margin):
    """Two one-sided bootstrap tests. Returns (p_tost, equivalent at 0.05)."""
    s = np.asarray(samples, float)
    p_hi = float(np.mean(s >= margin))
    p_lo = float(np.mean(s <= -margin))
    p = max(p_hi, p_lo)
    return p, p < 0.05


def boot_cell(eng_by_id, afr_by_id, difficulty, n_boot, rng, selection_mode="adaptive",
              n_folds=5, fold_seed=0, debiased=False):
    """Clustered bootstrap over question ids (paired English/African draw)."""
    ids = np.array(sorted(set(eng_by_id) & set(afr_by_id)))
    fold_map = make_fold_map(ids, n_folds=n_folds, seed=fold_seed)
    point = contrast(eng_by_id, afr_by_id, list(ids), difficulty, selection_mode,
                     fold_map, n_folds, debiased)
    dau, dec = [], []
    n = len(ids)
    for _ in range(n_boot):
        draw = list(ids[rng.integers(0, n, n)])
        r = contrast(eng_by_id, afr_by_id, draw, difficulty, selection_mode,
                     fold_map, n_folds, debiased)
        if r is not None:
            dau.append(r["dAUROC"])
            dec.append(r["dECE"])
    return point, np.asarray(dau), np.asarray(dec)


def summarise(name, samples, margin, point_val):
    lo95, hi95 = np.quantile(samples, [0.025, 0.975])
    lo90, hi90 = np.quantile(samples, [0.05, 0.95])
    se = float(samples.std(ddof=1))
    mde = 2.8 * se
    p, equiv = tost(samples, margin)
    powered = mde <= margin
    verdict = ("EQUIV" if equiv else ("inconcl" if not powered else "NOT-equiv"))
    return {
        "metric": name, "point": point_val, "lo95": lo95, "hi95": hi95,
        "lo90": lo90, "hi90": hi90, "se": se, "mde": mde, "p_tost": p,
        "powered": powered, "verdict": verdict, "margin": margin,
    }


def fmt_row(model, au, ec):
    return (f"  {model[:22]:22} "
            f"AUROC d={au['point']:+.3f} [{au['lo95']:+.3f},{au['hi95']:+.3f}] "
            f"SE{au['se']:.3f} MDE{au['mde']:.3f} {au['verdict']:9} | "
            f"ECE d={ec['point']:+.3f} [{ec['lo95']:+.3f},{ec['hi95']:+.3f}] "
            f"SE{ec['se']:.3f} MDE{ec['mde']:.3f} {ec['verdict']:9}")


def shared_ids(rows, models):
    """Sorted question ids with English and African rows for every model."""
    common = None
    for m in models:
        ids_m = set(rows[m]["eng"]) & set(rows[m]["afr"])
        common = ids_m if common is None else common & ids_m
    return sorted(common or ())


def debiased_check(rows, selection_mode="adaptive", n_folds=5, fold_seed=0, debiased=False):
    """Compare each model's dECE sign under the plug-in and debiased adaptive ECE (point estimates)."""
    models = sorted(rows)
    print(f"\n## dECE sign under plug-in vs debiased adaptive ECE "
          f"(selection={selection_mode})")
    print(f"  {'model':22} {'ECEafr':>7} {'ECEdeg':>7} {'dECE_L1':>8} | "
          f"{'dbECEafr':>8} {'dbECEdeg':>8} {'dECE_db':>8}  sign")
    flips = 0
    for m in models:
        eng_by_id, afr_by_id = rows[m]["eng"], rows[m]["afr"]
        difficulty = crossfit_difficulty(rows, m)
        ids = list(set(eng_by_id) & set(afr_by_id))
        fold_map = make_fold_map(ids, n_folds=n_folds, seed=fold_seed)
        result = contrast(eng_by_id, afr_by_id, ids, difficulty, selection_mode,
                          fold_map, n_folds, debiased)
        if result is None:
            print(f"  {m[:22]:22} (degenerate -- skipped)")
            continue
        ac, ay = pool(afr_by_id, ids)
        ec, ey, _ = select_english(eng_by_id, afr_by_id, ids, difficulty, result["a_star"],
                                   selection_mode, fold_map, n_folds)
        e_afr_l1, e_deg_l1 = ece(ac, ay), ece(ec, ey)
        e_afr_db = debiased_ece(ac, ay, adaptive=True)
        e_deg_db = debiased_ece(ec, ey, adaptive=True)
        d_l1, d_db = e_afr_l1 - e_deg_l1, e_afr_db - e_deg_db
        same = (d_l1 < 0) == (d_db < 0)
        flips += not same
        print(f"  {m[:22]:22} {e_afr_l1:7.3f} {e_deg_l1:7.3f} {d_l1:+8.3f} | "
              f"{e_afr_db:8.3f} {e_deg_db:8.3f} {d_db:+8.3f}  {'same' if same else 'flip'}")
    print(f"  {len(models)-flips}/{len(models)} cells keep the dECE sign after debiasing "
          f"({flips} flips)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="items_*_tp.csv (model,lang,id,rotation,conf,correct)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", default="", help="label for the output header")
    ap.add_argument("--mode", choices=["boot", "debiased"], default="boot",
                    help="boot = clustered-bootstrap CIs and TOST; debiased = dECE sign check")
    ap.add_argument("--point-only", action="store_true",
                    help="report selection diagnostics and point estimates without bootstrap CIs")
    ap.add_argument("--debiased-ece", action="store_true",
                    help="use the debiased (Kumar/Roelofs) ECE estimator inside the bootstrap")
    ap.add_argument("--selection-mode", choices=["adaptive", "outer-crossfit"],
                    default="adaptive",
                    help="outer-crossfit fits the hard-tail cutoff out of fold")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--fold-seed", type=int, default=0)
    args = ap.parse_args()
    debiased = args.debiased_ece

    rows = load(args.csv)
    models = sorted(rows)
    if args.point_only:
        print(f"# accuracy-controlled point estimates  task={args.task or args.csv}")
        print(f"# models: {models}")
        print(f"# selection: {args.selection_mode}; outer folds={args.n_folds}, "
              f"fold seed={args.fold_seed}; ECE={'debiased' if debiased else 'plug-in'}")
        for model in models:
            eng_by_id, afr_by_id = rows[model]["eng"], rows[model]["afr"]
            ids = sorted(set(eng_by_id) & set(afr_by_id))
            difficulty = crossfit_difficulty(rows, model)
            fold_map = make_fold_map(ids, args.n_folds, args.fold_seed)
            result = contrast(eng_by_id, afr_by_id, ids, difficulty,
                              args.selection_mode, fold_map, args.n_folds, debiased)
            if result is None:
                print(f"  {model}: degenerate -- skipped")
                continue
            print(f"  {model}: a*(Afr)={result['a_star']:.3f}  "
                  f"engSelected={result['eng_deg_acc']:.3f}  "
                  f"gap={result['acc_gap']:+.3f}  n_eng={result['n_eng']}  "
                  f"dAUROC={result['dAUROC']:+.3f}  dECE={result['dECE']:+.3f}")

        common_ids = shared_ids(rows, models)
        common_results = []
        for model in models:
            difficulty = crossfit_difficulty(rows, model)
            fold_map = make_fold_map(common_ids, args.n_folds, args.fold_seed)
            result = contrast(rows[model]["eng"], rows[model]["afr"], common_ids,
                              difficulty, args.selection_mode, fold_map, args.n_folds,
                              debiased)
            if result is not None:
                common_results.append(result)
        if common_results:
            print("\n## Pooled common-ID point")
            print(f"  common ids={len(common_ids)}; "
                  f"dAUROC={np.mean([r['dAUROC'] for r in common_results]):+.3f}; "
                  f"dECE={np.mean([r['dECE'] for r in common_results]):+.3f}; "
                  f"mean accuracy gap={np.mean([r['acc_gap'] for r in common_results]):+.3f}; "
                  f"max |gap|={max(abs(r['acc_gap']) for r in common_results):.3f}")
        return
    if args.mode == "debiased":
        print(f"# debiased-ECE sign check  task={args.task or args.csv}")
        debiased_check(rows, args.selection_mode, args.n_folds, args.fold_seed, debiased)
        return
    print(f"# matched-accuracy clustered bootstrap (id-level, n_boot={args.n_boot})  task={args.task or args.csv}")
    print(f"# models: {models}")
    print(f"# margins: AUROC +/-{MARGIN['auroc']}  ECE +/-{MARGIN['ece']}")
    print(f"# selection: {args.selection_mode}; outer folds={args.n_folds}, fold seed={args.fold_seed}")
    print("# dAUROC<0 or dECE>0 favours selected-hard English; EQUIV = within margin")

    rng = np.random.default_rng(args.seed)
    pooled_au, pooled_ec = [], []  # per-replicate mean delta across models, shared id draw
    per_model = {}
    print("\n## Per-model (95% CI in brackets)")
    for mi, m in enumerate(models):
        eng_by_id, afr_by_id = rows[m]["eng"], rows[m]["afr"]
        difficulty = crossfit_difficulty(rows, m)
        point, dau, dec = boot_cell(eng_by_id, afr_by_id, difficulty, args.n_boot,
                                    np.random.default_rng(args.seed + 101 * (mi + 1)),
                                    args.selection_mode, args.n_folds, args.fold_seed, debiased)
        if point is None or not len(dau):
            print(f"  {m[:22]:22} (degenerate -- skipped)")
            continue
        au = summarise("auroc", dau, MARGIN["auroc"], point["dAUROC"])
        ec = summarise("ece", dec, MARGIN["ece"], point["dECE"])
        per_model[m] = (point, au, ec)
        print(fmt_row(m, au, ec))
        print(f"      a*(Afr)={point['a_star']:.3f}  engDeg acc={point['eng_deg_acc']:.3f}  "
              f"gap={point['acc_gap']:+.3f}  n_engDeg={point['n_eng']}")

    print("\n## Pooled across models (shared id draw per replicate)")
    diffs = {m: crossfit_difficulty(rows, m) for m in models}
    common = np.array(shared_ids(rows, models))
    n = len(common)
    fold_map = make_fold_map(common, n_folds=args.n_folds, seed=args.fold_seed)
    pooled_points = []
    for m in per_model:
        result = contrast(rows[m]["eng"], rows[m]["afr"], list(common), diffs[m],
                          args.selection_mode, fold_map, args.n_folds, debiased)
        if result is not None:
            pooled_points.append(result)
    p_au = np.mean([result["dAUROC"] for result in pooled_points])
    p_ec = np.mean([result["dECE"] for result in pooled_points])
    for _ in range(args.n_boot):
        draw = list(common[rng.integers(0, n, n)])
        au_r, ec_r = [], []
        for m in per_model:
            r = contrast(rows[m]["eng"], rows[m]["afr"], draw, diffs[m],
                         args.selection_mode, fold_map, args.n_folds, debiased)
            if r is not None:
                au_r.append(r["dAUROC"])
                ec_r.append(r["dECE"])
        if au_r:
            pooled_au.append(np.mean(au_r))
            pooled_ec.append(np.mean(ec_r))
    pooled_au, pooled_ec = np.asarray(pooled_au), np.asarray(pooled_ec)
    pau = summarise("auroc", pooled_au, MARGIN["auroc"], p_au)
    pec = summarise("ece", pooled_ec, MARGIN["ece"], p_ec)
    print(fmt_row("POOLED", pau, pec))
    print(f"      common ids={n}; mean point accuracy gap="
          f"{np.mean([result['acc_gap'] for result in pooled_points]):+.3f}; "
          f"max |gap|={max(abs(result['acc_gap']) for result in pooled_points):.3f}")

    valid_models = sorted(per_model)
    n_equiv_au = sum(per_model[m][1]["verdict"] == "EQUIV" for m in valid_models)
    n_equiv_ec = sum(per_model[m][2]["verdict"] == "EQUIV" for m in valid_models)
    n_resid_au = sum(per_model[m][1]["point"] < -MARGIN["auroc"] and per_model[m][1]["hi95"] < 0 for m in valid_models)
    n_resid_ec = sum(per_model[m][2]["point"] > MARGIN["ece"] and per_model[m][2]["lo95"] > 0 for m in valid_models)
    print(f"\n## Summary: AUROC {n_equiv_au}/{len(valid_models)} cells equivalent, {n_resid_au} with a clear residual; "
          f"ECE {n_equiv_ec}/{len(valid_models)} equivalent, {n_resid_ec} with a clear residual.")


if __name__ == "__main__":
    main()
