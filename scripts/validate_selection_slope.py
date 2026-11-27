#!/usr/bin/env python3
"""Simulation check that the bootstrap slope s_m = Cov(dsep*, dAUROC*) / Var(dsep*) from
selection_bound_corrected.cell_point_and_cov recovers the structural selection-response slope.

Builds synthetic AfriMMLU-shaped worlds (8 cells, 500 items, Gaussian-logit MCQ responses with
a shared item difficulty) where the true slope is traced on a huge-sample cell, runs the real
estimator, and reports its bias. A second world adds heterogeneous per-item logit noise, which
moves AUROC at fixed separation. Writes results/analysis/validate_selection_slope.txt.

    python -m scripts.validate_selection_slope
"""
from __future__ import annotations

import os
from collections import defaultdict

import numpy as np

from africal.metrics import auroc
from scripts import matched_robustness as mr
from scripts.selection_bound_corrected import cell_point_and_cov

# Run configuration (about 8 min on CPU; echoed in the output header).
N_ITEMS = 500          # items per cell (matches AfriMMLU shape)
N_CELLS = 8            # synthetic "models"
ENG_ROT = 4           # English rotations per item
AFR_LANGS = 4         # African languages pooled into rows[m]['afr']
AFR_ROT = 4           # African rotations per language
K = 4                  # MCQ options (AfriMMLU)
B_DIFF = 1.10          # difficulty loading b
SIGMA_BASE = 1.00      # homogeneous correct-option logit sd (world 1)
SIGMA_LO, SIGMA_HI = 0.60, 1.40   # heterogeneous sds (world 2 off-channel)

R_WORLDS = 30          # independent worlds for the estimator's sampling distribution
N_BOOT = 400           # per-cell id-bootstrap replicates inside cell_point_and_cov
HUGE_ROT = 80          # rotations/language in the huge-sample noiseless cell (beta_true)
GRID_DACC = 0.06       # half-width of the a* grid around the operating point
GRID_N = 9             # a* grid points

# Per-cell skill: mu_E gives English accuracy ~0.6-0.7, mu_A gives African ~0.30-0.38.
BASE_MU_E = 1.45
BASE_MU_A = 0.18
MU_E_JIT = np.array([-0.25, -0.10, 0.00, 0.08, 0.15, 0.22, 0.30, 0.40])
MU_A_JIT = np.array([-0.10, -0.05, 0.00, 0.03, 0.06, 0.09, 0.12, 0.16])


def cell_skill(c):
    return BASE_MU_E + MU_E_JIT[c % N_CELLS], BASE_MU_A + MU_A_JIT[c % N_CELLS]


def _gen_rows(n_rows, item_mean, sigma, rng):
    """n_rows (conf, correct) pairs: gold logit ~ N(item_mean, sigma), K-1 distractors ~ N(0, 1).

    Same mechanics as null_model.null_curve (option 0 is gold, conf = max softmax).
    """
    logits = rng.normal(0.0, 1.0, size=(n_rows, K))
    logits[:, 0] = rng.normal(item_mean, sigma, size=n_rows)
    z = logits - logits.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    pred = p.argmax(1)
    conf = p.max(1)
    correct = (pred == 0).astype(int)
    return list(zip(conf.tolist(), correct.tolist()))


def _item_difficulty_and_sigma(rng, heterogeneous):
    """Shared item difficulty delta_i and per-item gold-logit sd.

    If heterogeneous, half the items get SIGMA_LO and half SIGMA_HI, independent of delta_i.
    """
    delta = rng.normal(0.0, 1.0, size=N_ITEMS)
    if heterogeneous:
        half = N_ITEMS // 2
        sig = np.array([SIGMA_LO] * half + [SIGMA_HI] * (N_ITEMS - half))
        rng.shuffle(sig)
    else:
        sig = np.full(N_ITEMS, SIGMA_BASE)
    return delta, sig


def make_world(seed, heterogeneous):
    """rows[model]['eng'|'afr'][id] = [(conf, correct), ...] for N_CELLS cells.

    Item difficulty is shared by English and African.
    """
    rng = np.random.default_rng(seed)
    delta, sig = _item_difficulty_and_sigma(rng, heterogeneous)

    rows = {}
    for c in range(N_CELLS):
        mu_E, mu_A = cell_skill(c)
        eng = defaultdict(list)
        afr = defaultdict(list)
        for i in range(N_ITEMS):
            eng_mean = mu_E - B_DIFF * delta[i]
            afr_mean = mu_A - B_DIFF * delta[i]
            eng[i] = _gen_rows(ENG_ROT, eng_mean, sig[i], rng)
            afr[i] = _gen_rows(AFR_LANGS * AFR_ROT, afr_mean, sig[i], rng)
        rows[f"cell{c}"] = {"eng": dict(eng), "afr": dict(afr)}
    return rows


def _huge_cell(c, heterogeneous, seed):
    """(eng_by_id, afr_by_id, difficulty) for one huge-sample cell (HUGE_ROT rows per item).

    difficulty comes from crossfit_difficulty over independent huge draws of the other cells.
    """
    rng = np.random.default_rng(seed)
    delta, sig = _item_difficulty_and_sigma(rng, heterogeneous)

    mu_E, mu_A = cell_skill(c)
    eng, afr = {}, {}
    for i in range(N_ITEMS):
        eng[i] = _gen_rows(HUGE_ROT, mu_E - B_DIFF * delta[i], sig[i], rng)
        afr[i] = _gen_rows(HUGE_ROT, mu_A - B_DIFF * delta[i], sig[i], rng)

    donor_rows = {}
    rng2 = np.random.default_rng(seed + 777)
    for c2 in range(N_CELLS):
        if c2 == c:
            continue
        mu_E2, _ = cell_skill(c2)
        deng = {}
        for i in range(N_ITEMS):
            deng[i] = _gen_rows(HUGE_ROT, mu_E2 - B_DIFF * delta[i], sig[i], rng2)
        donor_rows[f"cell{c2}"] = {"eng": deng, "afr": {}}
    # crossfit_difficulty excludes the target by name, so it must be present.
    donor_rows[f"cell{c}"] = {"eng": eng, "afr": afr}
    difficulty = mr.crossfit_difficulty(donor_rows, f"cell{c}")
    return eng, afr, difficulty


def trace_beta_true(c, heterogeneous, seed):
    """True slope of dAUROC on dsep as the English target accuracy a* sweeps a grid.

    The operating point is the African pooled accuracy. Returns the OLS slope over the
    grid and the central-difference slope at the operating point.
    """
    eng, afr, difficulty = _huge_cell(c, heterogeneous, seed)
    ids = sorted(set(eng) & set(afr))
    ac, ay = mr.pool(afr, ids)
    a_op = float(ay.mean())
    sep_afr = mr.sep(ac, ay)
    au_afr = auroc(ac, ay)

    grid = np.linspace(a_op - GRID_DACC, a_op + GRID_DACC, GRID_N)
    xs, ys = [], []
    for a_star in grid:
        a_star = float(min(max(a_star, 0.02), 0.98))
        ec, ey = mr.degrade_hardest(eng, ids, difficulty, a_star)
        if ey.size == 0 or ey.min() == ey.max():
            xs.append(np.nan)
            ys.append(np.nan)
            continue
        dsep = sep_afr - mr.sep(ec, ey)
        dau = au_afr - auroc(ec, ey)
        xs.append(dsep)
        ys.append(dau)
    xs, ys = np.asarray(xs), np.asarray(ys)
    ok = ~(np.isnan(xs) | np.isnan(ys))
    xs, ys, g = xs[ok], ys[ok], grid[ok]

    beta_ols = float(np.polyfit(xs, ys, 1)[0]) if xs.size >= 3 and np.ptp(xs) > 1e-9 else np.nan
    # Central difference using the grid points either side of the operating point.
    j = int(np.argmin(np.abs(g - a_op)))
    if 1 <= j < len(g) - 1 and abs(xs[j + 1] - xs[j - 1]) > 1e-9:
        beta_cd = float((ys[j + 1] - ys[j - 1]) / (xs[j + 1] - xs[j - 1]))
    else:
        beta_cd = beta_ols
    return dict(beta_ols=beta_ols, beta_cd=beta_cd, a_op=a_op,
                dsep_op=float(xs[j]) if xs.size else np.nan,
                n_grid=int(xs.size))


def estimate_slopes_one_world(rows, seed):
    """Per-cell s_m = cov[0,1]/cov[0,0] from cell_point_and_cov."""
    slopes = []
    for mi, m in enumerate(sorted(rows)):
        difficulty = mr.crossfit_difficulty(rows, m)
        _, _, cov = cell_point_and_cov(
            rows[m]["eng"], rows[m]["afr"], difficulty, N_BOOT,
            np.random.default_rng(seed + 101 * (mi + 1)))
        slopes.append(cov[0, 1] / cov[0, 0] if cov[0, 0] > 0 else np.nan)
    return np.array(slopes)


def _accuracy_check(rows):
    """Per-cell English and African accuracy."""
    eng_acc, afr_acc = [], []
    for m in sorted(rows):
        ey = [corr for recs in rows[m]["eng"].values() for _, corr in recs]
        ay = [corr for recs in rows[m]["afr"].values() for _, corr in recs]
        eng_acc.append(np.mean(ey))
        afr_acc.append(np.mean(ay))
    return np.array(eng_acc), np.array(afr_acc)


def run_world(out, label, heterogeneous, base_seed):
    out.append(f"\n{'='*78}")
    out.append(f"world {label}")
    out.append(f"{'='*78}")

    beta_true_ols, beta_true_cd, a_ops = [], [], []
    for c in range(N_CELLS):
        bt = trace_beta_true(c, heterogeneous, seed=base_seed + 5000 + c)
        beta_true_ols.append(bt["beta_ols"])
        beta_true_cd.append(bt["beta_cd"])
        a_ops.append(bt["a_op"])
    beta_true_ols = np.array(beta_true_ols)
    beta_true_cd = np.array(beta_true_cd)
    bt_pooled_ols = float(np.nanmean(beta_true_ols))
    bt_pooled_cd = float(np.nanmean(beta_true_cd))

    rows0 = make_world(base_seed, heterogeneous)
    eng_acc, afr_acc = _accuracy_check(rows0)
    out.append("\n-- generative operating point (one realistic world) --")
    out.append(f"  English accuracy across cells: mean {eng_acc.mean():.3f} "
               f"[{eng_acc.min():.3f}, {eng_acc.max():.3f}]")
    out.append(f"  African accuracy across cells: mean {afr_acc.mean():.3f} "
               f"[{afr_acc.min():.3f}, {afr_acc.max():.3f}]")

    out.append("\n-- true selection-response slope beta_sel (huge-sample trace) --")
    out.append(f"  {'cell':6} {'a_op':>6} {'beta_true(OLS grid)':>20} {'beta_true(central-diff)':>24}")
    for c in range(N_CELLS):
        out.append(f"  cell{c:<2} {a_ops[c]:6.3f} {beta_true_ols[c]:20.3f} {beta_true_cd[c]:24.3f}")
    out.append(f"  pooled beta_true: OLS {bt_pooled_ols:+.3f}  central-diff {bt_pooled_cd:+.3f}")

    est = np.full((R_WORLDS, N_CELLS), np.nan)
    for r in range(R_WORLDS):
        rows = make_world(base_seed + 13 * (r + 1), heterogeneous)
        est[r, :] = estimate_slopes_one_world(rows, seed=base_seed + 13 * (r + 1))

    est_mean = np.nanmean(est, axis=0)
    est_sd = np.nanstd(est, axis=0, ddof=1)
    est_pooled = np.nanmean(est)
    est_pooled_sd = np.nanstd(np.nanmean(est, axis=1), ddof=1)  # sd of the per-world mean

    # Bias is measured against the OLS-grid truth; the central difference uses a single
    # pair of grid points and is unstable when their dsep values nearly coincide.
    out.append("\n-- estimated slope s_m = Cov_m(dsep*,dAUROC*)/Var_m(dsep*)  "
               f"(cell_point_and_cov, n_boot={N_BOOT}, R={R_WORLDS} worlds) --")
    out.append("  (bias vs beta_true OLS-grid slope; central-diff shown as a local check)")
    out.append(f"  {'cell':6} {'true(OLS)':>10} {'true(cd)':>9} {'est mean':>10} {'est sd':>9} "
               f"{'bias':>9} {'bias/true':>10}")
    for c in range(N_CELLS):
        bias = est_mean[c] - beta_true_ols[c]
        frac = bias / beta_true_ols[c] if abs(beta_true_ols[c]) > 1e-9 else np.nan
        out.append(f"  cell{c:<2} {beta_true_ols[c]:10.3f} {beta_true_cd[c]:9.3f} {est_mean[c]:10.3f} "
                   f"{est_sd[c]:9.3f} {bias:+9.3f} {frac:+10.1%}")
    pooled_bias = est_pooled - bt_pooled_ols
    pooled_frac = pooled_bias / bt_pooled_ols if abs(bt_pooled_ols) > 1e-9 else np.nan
    out.append(f"  pooled: beta_true(OLS) {bt_pooled_ols:+.3f}  est {est_pooled:+.3f} "
               f"(world-mean sd {est_pooled_sd:.3f})  bias {pooled_bias:+.3f} ({pooled_frac:+.1%})")

    est_max_per_world = np.nanmax(est, axis=1)
    out.append("\n-- largest cell slope (the bound uses the maximum over cells) --")
    out.append(f"  estimated max cell slope per world: mean {np.nanmean(est_max_per_world):+.3f} "
               f"[{np.nanmin(est_max_per_world):+.3f}, {np.nanmax(est_max_per_world):+.3f}]")
    out.append(f"  true max cell beta_sel(OLS) = {float(np.nanmax(beta_true_ols)):+.3f}")

    return dict(bt_pooled_ols=bt_pooled_ols, pooled_bias=pooled_bias, pooled_frac=pooled_frac)


def main():
    out = []
    out.append("# Bootstrap covariance slope s_m against the structural selection-response "
               "slope beta_sel")
    out.append("# Estimator: cell_point_and_cov from selection_bound_corrected.py; "
               "s_m = cov[0,1]/cov[0,0].")
    out.append(f"# N_ITEMS={N_ITEMS}, N_CELLS={N_CELLS}, K={K}, b={B_DIFF}; "
               f"Eng rot={ENG_ROT}, Afr={AFR_LANGS}x{AFR_ROT}={AFR_LANGS * AFR_ROT} rows/item "
               "(languages pooled).")
    out.append(f"# R_WORLDS={R_WORLDS}, N_BOOT={N_BOOT}, beta_true: HUGE_ROT={HUGE_ROT}, "
               f"a* grid {GRID_N} pts +/-{GRID_DACC}.")

    worlds = [
        ("1", run_world(out, "1: homogeneous sigma", heterogeneous=False, base_seed=20260610)),
        ("2", run_world(out, "2: heterogeneous sigma (off-dsep channel)", heterogeneous=True,
                        base_seed=40520260)),
    ]

    out.append(f"\n{'='*78}")
    out.append("summary: pooled slope by world")
    out.append(f"{'='*78}")
    out.append(f"  {'world':6} {'beta_true(OLS)':>15} {'bias':>8} {'bias/true':>10}")
    for name, w in worlds:
        out.append(f"  {name:6} {w['bt_pooled_ols']:+15.3f} {w['pooled_bias']:+8.3f} "
                   f"{w['pooled_frac']:+10.1%}")

    text = "\n".join(out) + "\n"
    dest = "results/analysis/validate_selection_slope.txt"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "w") as f:
        f.write(text)
    print(text)
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
