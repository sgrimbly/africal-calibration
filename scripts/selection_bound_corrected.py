#!/usr/bin/env python3
"""Selection-bias bound for the matched contrast, corrected for measurement error.

matched_robustness.py (A) regresses per-model dAUROC on dsep and reads the intercept as the
residual without hard-item compression. Both variables are noisy and share sampling error, so
here each model's (dsep, dAUROC) error covariance comes from an id-clustered bootstrap, feeding
a method-of-moments errors-in-variables fit and a worst-case range of ybar - beta * xbar over
the per-model bootstrap slopes. The naive intercept gets an HC3 interval with a t(n-2) reference.
"""
from __future__ import annotations

import argparse

import numpy as np
from scipy import stats

from africal.metrics import auroc
from scripts import matched_robustness as mr


def cell_point_and_cov(eng_by_id, afr_by_id, difficulty, n_boot, rng):
    """Point (dsep, dAUROC) for one model and its 2x2 bootstrap covariance.

    The degradation is re-run inside every replicate, so the covariance includes the
    selection step.
    """
    ids = np.array(sorted(set(eng_by_id) & set(afr_by_id)))
    pt = mr.point_crossfit(eng_by_id, afr_by_id, difficulty)
    x0 = pt["sep_afr"] - pt["sep_deg"]
    y0 = pt["dAUROC"]
    n = len(ids)
    xs, ys = [], []
    for _ in range(n_boot):
        draw = list(ids[rng.integers(0, n, n)])
        ac, ay = mr.pool(afr_by_id, draw)
        if ay.size == 0 or ay.min() == ay.max():
            continue
        a_star = float(ay.mean())
        ec, ey = mr.degrade_hardest(eng_by_id, draw, difficulty, a_star)
        if ey.size == 0 or ey.min() == ey.max():
            continue
        sx = mr.sep(ac, ay) - mr.sep(ec, ey)
        sy = auroc(ac, ay) - auroc(ec, ey)
        if np.isnan(sx) or np.isnan(sy):
            continue
        xs.append(sx)
        ys.append(sy)
    xs, ys = np.asarray(xs), np.asarray(ys)
    cov = np.cov(np.vstack([xs, ys]), ddof=1)
    return x0, y0, cov


def eiv_fit(x, y, covs):
    """Method-of-moments EIV regression with known per-cell error covariance."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    sxx = float(np.var(x, ddof=1))
    sxy = float(np.cov(x, y, ddof=1)[0, 1])
    vx = float(np.mean([c[0, 0] for c in covs]))
    vxy = float(np.mean([c[0, 1] for c in covs]))
    lam = (sxx - vx) / sxx if sxx > 0 else np.nan
    denom = sxx - vx
    if denom <= 0:
        return dict(slope=np.nan, intercept=np.nan, lam=lam, vx=vx, vxy=vxy, unstable=True)
    beta = (sxy - vxy) / denom
    rho = float(np.mean(y) - beta * np.mean(x))
    return dict(slope=beta, intercept=rho, lam=lam, vx=vx, vxy=vxy, unstable=False)


def hc3_intercept_ci(x, y, alpha=0.05):
    """HC3-robust CI for the naive OLS intercept, t_{n-2} reference (small-n)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    X = np.vstack([np.ones(n), x]).T
    XtXi = np.linalg.inv(X.T @ X)
    beta = XtXi @ X.T @ y
    e = y - X @ beta
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    omega = (e / (1.0 - h)) ** 2
    V = XtXi @ (X.T * omega) @ X @ XtXi
    se0 = float(np.sqrt(V[0, 0]))
    tcrit = float(stats.t.ppf(1 - alpha / 2, df=n - 2))
    return float(beta[0]), float(beta[0] - tcrit * se0), float(beta[0] + tcrit * se0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--task", default="")
    ap.add_argument("--n-boot", type=int, default=1000, help="per-cell replicates for the error covariance")
    ap.add_argument("--n-cell-boot", type=int, default=5000, help="cell-resampling draws for the corrected-intercept CI")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = mr.load(args.csv)
    models = sorted(rows)
    print(f"# selection-bias bound, measurement-error corrected  task={args.task or args.csv}")
    print(f"# models ({len(models)}): {models}")
    print(f"# per-cell replicates={args.n_boot}; cell-bootstrap draws={args.n_cell_boot}\n")

    xs, ys, covs = [], [], []
    print(f"  {'model':24} {'dsep':>8} {'dAUROC':>8} {'SD(dsep)':>9} {'SD(dAUROC)':>10} {'corr(err)':>9}")
    for mi, m in enumerate(models):
        difficulty = mr.crossfit_difficulty(rows, m)
        x0, y0, cov = cell_point_and_cov(
            rows[m]["eng"], rows[m]["afr"], difficulty, args.n_boot,
            np.random.default_rng(args.seed + 101 * (mi + 1)))
        xs.append(x0)
        ys.append(y0)
        covs.append(cov)
        rho_err = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
        print(f"  {m[:24]:24} {x0:+8.3f} {y0:+8.3f} {np.sqrt(cov[0,0]):9.4f} "
              f"{np.sqrt(cov[1,1]):10.4f} {rho_err:+9.2f}")
    xs, ys = np.asarray(xs), np.asarray(ys)

    # Naive OLS, as in matched_robustness.py (A).
    b1, b0 = np.polyfit(xs, ys, 1)
    b0_hc3, lo_hc3, hi_hc3 = hc3_intercept_ci(xs, ys)
    print("\n## Naive OLS")
    print(f"  dAUROC = {b0:+.3f} + {b1:+.2f}*dsep   (n={len(models)} cells)")
    print(f"  HC3-robust intercept CI (t_{{n-2}}): {b0_hc3:+.3f}  95% [{lo_hc3:+.3f},{hi_hc3:+.3f}]")

    fit = eiv_fit(xs, ys, covs)
    print("\n## Errors-in-variables corrected fit (known error covariance from the id bootstrap)")
    print(f"  reliability of dsep across cells: lambda = {fit['lam']:.2f}")
    print(f"  mean error var(dsep) = {fit['vx']:.5f};  mean error cov(dsep,dAUROC) = {fit['vxy']:+.5f}")
    if fit["unstable"]:
        print("  Sxx - Vx <= 0: corrected slope undefined")
    else:
        print(f"  corrected slope = {fit['slope']:+.2f}  (naive {b1:+.2f})")
        print(f"  corrected intercept = {fit['intercept']:+.3f}  (naive {b0:+.3f})")

    # Resample models (with their own error covariances) for the corrected-intercept CI.
    rng = np.random.default_rng(args.seed + 9999)
    k = len(models)
    bs, n_skip = [], 0
    for _ in range(args.n_cell_boot):
        idx = rng.integers(0, k, k)
        xb, yb = xs[idx], ys[idx]
        if np.ptp(xb) < 1e-9:
            n_skip += 1
            continue
        f = eiv_fit(xb, yb, [covs[i] for i in idx])
        if f["unstable"] or np.isnan(f["intercept"]):
            n_skip += 1
            continue
        bs.append(f["intercept"])
    bs = np.asarray(bs)
    if bs.size:
        lo, hi = np.quantile(bs, [0.025, 0.975])
        print(f"  cell-bootstrap 95% CI for corrected intercept: [{lo:+.3f},{hi:+.3f}]  "
              f"({bs.size} usable draws, {n_skip} skipped)")
    # Worst-case bound: rho(beta) = ybar - beta*xbar over the per-model error slopes.
    xbar, ybar = float(np.mean(xs)), float(np.mean(ys))
    se_xbar = float(np.sqrt(np.mean([c[0, 0] for c in covs]) / len(models)))
    err_slopes = np.array([c[0, 1] / c[0, 0] for c in covs])
    print("\n## Worst-case sensitivity bound: residual rho(beta) = ybar - beta*xbar")
    print(f"  mean compression xbar = {xbar:+.3f} (sampling SE {se_xbar:.3f}); pooled dAUROC ybar = {ybar:+.3f}")
    print("  per-cell error slopes (bootstrap Cov/Var):")
    print(f"    min {err_slopes.min():+.2f}  mean {err_slopes.mean():+.2f}  max {err_slopes.max():+.2f}")
    for label, beta in [("no correction (beta=0)", 0.0),
                        ("naive OLS slope", b1),
                        ("mean error slope", float(err_slopes.mean())),
                        ("max error slope", float(err_slopes.max()))]:
        print(f"    rho({label:38s} beta={beta:+.2f}) = {ybar - beta * xbar:+.3f}")
    rho_worst = ybar - float(err_slopes.max()) * xbar
    print(f"  residual range [{rho_worst:+.3f}, {ybar:+.3f}]")


if __name__ == "__main__":
    main()
