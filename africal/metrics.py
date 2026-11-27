"""Calibration and selective-prediction metrics on plain numpy arrays.

Inputs are ``confidence`` [N] in [0, 1] and binary ``correct`` [N]. Shared by every
analysis script in the paper.
"""
from __future__ import annotations

import numpy as np

# np.trapezoid replaced np.trapz in NumPy 2.0.
_trapezoid = getattr(np, "trapezoid", getattr(np, "trapz", None))

__all__ = [
    "auroc",
    "expected_calibration_error", "adaptive_ece", "max_calibration_error",
    "debiased_squared_ce", "debiased_ece",
    "brier_score", "murphy_brier_decomposition",
    "overconfidence_rate", "reliability_curve",
    "risk_coverage_curve", "aurc", "excess_aurc",
    "coverage_at_risk", "coverage_to_match_risk",
    "bootstrap_ci",
]


def _bin_stats(conf, correct, n_bins, adaptive):
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if adaptive:  # equal-mass bins via empirical quantiles
        edges = np.quantile(conf, np.linspace(0.0, 1.0, n_bins + 1))
        edges[0], edges[-1] = 0.0, 1.0
        edges = np.unique(edges)
    else:  # equal-width bins on [0, 1]
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(conf, edges[1:-1], right=False)
    n_actual = len(edges) - 1
    accs = np.zeros(n_actual)
    confs = np.zeros(n_actual)
    counts = np.zeros(n_actual)
    for b in range(n_actual):
        m = idx == b
        counts[b] = m.sum()
        if counts[b] > 0:
            accs[b] = correct[m].mean()
            confs[b] = conf[m].mean()
    return accs, confs, counts


def expected_calibration_error(conf, correct, n_bins: int = 15, adaptive: bool = False) -> float:
    """Weighted mean |accuracy - confidence| across confidence bins."""
    accs, confs, counts = _bin_stats(conf, correct, n_bins, adaptive)
    n = counts.sum()
    if n == 0:
        return float("nan")
    return float(np.sum((counts / n) * np.abs(accs - confs)))


def adaptive_ece(conf, correct, n_bins: int = 15) -> float:
    """ECE with equal-mass bins (robust to confidence pile-ups)."""
    return expected_calibration_error(conf, correct, n_bins, adaptive=True)


def debiased_squared_ce(conf, correct, n_bins: int = 15, adaptive: bool = True) -> float:
    """Bias-corrected squared calibration error (Kumar et al. 2019).

    Subtracts each bin's accuracy variance estimate acc_b(1-acc_b)/(n_b-1) from the
    squared gap (bins with n_b <= 1 keep the raw gap). The result can be slightly
    negative near zero calibration error and is returned unclamped.
    """
    accs, confs, counts = _bin_stats(conf, correct, n_bins, adaptive)
    n = counts.sum()
    if n == 0:
        return float("nan")
    gap2 = (accs - confs) ** 2
    var = np.zeros_like(accs)
    big = counts > 1
    var[big] = accs[big] * (1.0 - accs[big]) / (counts[big] - 1.0)
    return float(np.sum((counts / n) * (gap2 - var)))


def debiased_ece(conf, correct, n_bins: int = 15, adaptive: bool = True) -> float:
    """Square root of :func:`debiased_squared_ce`, with negative values clamped to 0."""
    sce = debiased_squared_ce(conf, correct, n_bins, adaptive)
    if np.isnan(sce):
        return float("nan")
    return float(np.sqrt(max(sce, 0.0)))


def max_calibration_error(conf, correct, n_bins: int = 15, adaptive: bool = False) -> float:
    """Largest |accuracy - confidence| over non-empty bins."""
    accs, confs, counts = _bin_stats(conf, correct, n_bins, adaptive)
    mask = counts > 0
    if not mask.any():
        return float("nan")
    return float(np.max(np.abs(accs - confs)[mask]))


def brier_score(conf, correct) -> float:
    """Binary Brier on the predicted-class confidence: mean((conf - correct)^2)."""
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    return float(np.mean((conf - correct) ** 2))


def murphy_brier_decomposition(conf, correct, n_bins: int = 15,
                               adaptive: bool = True) -> dict:
    """Murphy (1973) decomposition of the binned binary Brier score.

    Confidences are grouped with the same bins as :func:`expected_calibration_error`
    (equal-mass by default, matching the adaptive-ECE tables). With bin weights
    n_k/N, bin mean confidence f_k, bin accuracy o_k and overall accuracy o:

        reliability = sum_k n_k/N (f_k - o_k)^2        (lower is better)
        resolution  = sum_k n_k/N (o_k - o)^2          (higher is better)
        uncertainty = o (1 - o)
        binned_brier = reliability - resolution + uncertainty

    The identity is exact for the Brier score of the bin-mean forecasts. The raw
    :func:`brier_score` also contains within-bin confidence variation, reported as
    ``within_bin = brier - binned_brier``. ``resolution_share`` is resolution /
    uncertainty, an accuracy-normalised separation measure (NaN when accuracy is 0
    or 1).
    """
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    keys = ("reliability", "resolution", "uncertainty", "binned_brier", "brier",
            "within_bin", "resolution_share")
    if conf.size == 0:
        return {k: float("nan") for k in keys}
    accs, confs, counts = _bin_stats(conf, correct, n_bins, adaptive)
    share = counts / counts.sum()
    base_rate = float(correct.mean())
    reliability = float(np.sum(share * (confs - accs) ** 2))
    resolution = float(np.sum(share * (accs - base_rate) ** 2))
    uncertainty = base_rate * (1.0 - base_rate)
    binned = reliability - resolution + uncertainty
    brier = brier_score(conf, correct)
    return {
        "reliability": reliability,
        "resolution": resolution,
        "uncertainty": float(uncertainty),
        "binned_brier": float(binned),
        "brier": brier,
        "within_bin": float(brier - binned),
        "resolution_share": float(resolution / uncertainty) if uncertainty > 0 else float("nan"),
    }


def overconfidence_rate(conf, correct, threshold: float = 0.5) -> float:
    """Fraction of *incorrect* predictions made with confidence >= threshold."""
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    wrong = correct == 0
    if wrong.sum() == 0:
        return 0.0
    return float((conf[wrong] >= threshold).mean())


def reliability_curve(conf, correct, n_bins: int = 15, adaptive: bool = False):
    """Return (bin_confidence, bin_accuracy, bin_count) for plotting reliability diagrams."""
    accs, confs, counts = _bin_stats(conf, correct, n_bins, adaptive)
    return confs, accs, counts


def risk_coverage_curve(conf, correct):
    """Sort by confidence (desc); return (coverage, risk) where risk = error among top-k."""
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    order = np.argsort(-conf)
    c = correct[order]
    n = len(c)
    coverage = np.arange(1, n + 1) / n
    risk = 1.0 - np.cumsum(c) / np.arange(1, n + 1)
    return coverage, risk


def aurc(conf, correct) -> float:
    """Area under the risk-coverage curve (lower is better)."""
    coverage, risk = risk_coverage_curve(conf, correct)
    return float(_trapezoid(risk, coverage))


def excess_aurc(conf, correct) -> float:
    """AURC minus the AURC of the optimal (correct-first) ranking.

    The optimal AURC depends only on accuracy, so the difference isolates the loss
    from imperfect ranking (0 = perfect).
    """
    coverage, risk = risk_coverage_curve(conf, correct)
    actual = float(_trapezoid(risk, coverage))
    correct = np.asarray(correct, dtype=float)
    opt_cov, opt_risk = risk_coverage_curve(correct, correct)
    optimal = float(_trapezoid(opt_risk, opt_cov))
    return actual - optimal


def _threshold_operating_points(conf, correct):
    """(coverage, risk) at each distinct confidence threshold, with ties grouped.

    Tied confidences are answered together, so the result does not depend on how
    ties are ordered; this matters when confidences pile up and AUROC is near 0.5.
    """
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    order = np.argsort(-conf, kind="mergesort")
    c_sorted = conf[order]
    cum_correct = np.cumsum(correct[order])
    idx = np.arange(1, len(c_sorted) + 1)
    boundary = np.ones(len(c_sorted), dtype=bool)
    boundary[:-1] = c_sorted[:-1] != c_sorted[1:]
    cov = idx[boundary] / len(c_sorted)
    risk = 1.0 - cum_correct[boundary] / idx[boundary]
    return cov, risk


def coverage_at_risk(conf, correct, target_risk: float) -> float:
    """Maximum coverage at a distinct-confidence threshold with selective risk <= target_risk.

    With non-discriminative confidence this collapses to 1.0 if the base error
    already meets the budget, else 0.0.
    """
    cov, risk = _threshold_operating_points(conf, correct)
    ok = cov[risk <= target_risk + 1e-12]
    return float(ok.max()) if ok.size else 0.0


def coverage_to_match_risk(conf, correct, english_risk: float) -> float:
    """Coverage-to-match-risk: the maximum coverage in this language whose selective
    risk does not exceed ``english_risk`` (usually ``1 - english_accuracy``)."""
    return coverage_at_risk(conf, correct, english_risk)


def bootstrap_ci(metric_fn, *arrays, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap CI for a metric over paired arrays.

    Returns (point_estimate, lo, hi). ``metric_fn`` takes the same positional
    arrays (resampled jointly by row).
    """
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(a) for a in arrays]
    n = len(arrays[0])
    point = metric_fn(*arrays)
    stats = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        stats[i] = metric_fn(*[a[idx] for a in arrays])
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi)


def auroc(conf, correct) -> float:
    """AUROC of confidence as a detector of correctness (0.5 = uninformative).

    Mann-Whitney U with average ranks for ties; NaN if all items share one outcome.
    """
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct)
    n_pos = int((correct == 1).sum())
    n_neg = len(correct) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    _, inv, cnt = np.unique(conf, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt)
    avg_rank = (csum - cnt + csum + 1) / 2.0
    ranks = avg_rank[inv]
    return float((ranks[correct == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
