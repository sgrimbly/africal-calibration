#!/usr/bin/env python3
"""Within-African confidence separation and calibration gap across the positivity cutoff (Belebele).

The matched-difficulty null is identified only on African items with cross-fit difficulty
<= d_cut. Using African data alone, this checks whether separation (mean conf on correct
minus mean conf on incorrect) and the per-item gap (mean conf - accuracy) change smoothly
across d_cut: binned separation, an in/out window contrast and a local-linear jump at d_cut,
each with a bootstrap-over-models CI.

    python -m scripts.within_african_smoothness
"""
from __future__ import annotations

import argparse

import numpy as np

from scripts.matched_accuracy_bootstrap import crossfit_difficulty, load

CSV_PATH = "results/analysis/items_belebele_tp.csv"

MIN_N = 100     # minimum English rows before the degradation may stop
SEED = 0
WINDOW = 0.10   # half-width (cross-fit-difficulty units) of the windows either side of d_cut


def degrade_cut(eng_by_id, sel_ids, difficulty, a_star, min_n=MIN_N):
    """Positivity cutoff: max difficulty among English ids kept, hardest first, to reach a_star.

    Same rule as positivity_diagnostic.degrade. African ids above d_cut are out of support.
    """
    order = sorted(sel_ids, key=lambda i: difficulty.get(i, 1.0))
    y, kept = [], []
    for i in order:
        for _, corr in eng_by_id.get(i, ()):
            y.append(corr)
        kept.append(i)
        if len(y) > min_n and np.mean(y) >= a_star:
            break
    d_cut = max((difficulty.get(i, 1.0) for i in kept), default=1.0)
    return d_cut


def afr_item_table(rows, model, difficulty):
    """Per African item: (difficulty, separation, n_corr, n_inc, mean_conf).

    Separation is nan when the item has no correct or no incorrect response.
    """
    out = []
    for i, recs in rows[model]["afr"].items():
        if i not in difficulty:
            continue
        c = np.array([cf for cf, _ in recs], float)
        y = np.array([corr for _, corr in recs], float)
        n1, n0 = int((y == 1).sum()), int((y == 0).sum())
        if n1 == 0 or n0 == 0:
            sepv = np.nan
        else:
            sepv = float(c[y == 1].mean() - c[y == 0].mean())
        out.append((difficulty[i], sepv, n1, n0, float(c.mean())))
    return out


def cluster_boot_ci(per_model_values, n_boot, seed=SEED):
    """(mean, lo, hi): mean of per-model values with a 95% bootstrap CI over models.

    NaN model values are ignored within each draw.
    """
    models = sorted(per_model_values)
    vals = np.array([per_model_values[m] for m in models], float)
    point = float(np.nanmean(vals))
    rng = np.random.default_rng(seed)
    k = len(models)
    bs = []
    for _ in range(n_boot):
        idx = rng.integers(0, k, k)
        v = vals[idx]
        v = v[~np.isnan(v)]
        if v.size == 0:
            continue
        bs.append(float(v.mean()))
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return point, float(lo), float(hi)


def weighted_sep(items):
    """Mean separation weighted by min(n_corr, n_inc); nan if no usable items.

    The smaller class count is the precision weight for a difference of means.
    """
    num, den = 0.0, 0.0
    for _, sepv, n1, n0, _ in items:
        if np.isnan(sepv):
            continue
        w = float(min(n1, n0))
        num += w * sepv
        den += w
    return num / den if den > 0 else np.nan


def insider_outsider(items, d_cut, window=WINDOW):
    """(sep_in, sep_out, sep_out - sep_in, n_in, n_out) for the windows either side of d_cut."""
    ins = [it for it in items if d_cut - window < it[0] <= d_cut]
    out = [it for it in items if d_cut < it[0] <= d_cut + window]
    s_in = weighted_sep(ins)
    s_out = weighted_sep(out)
    diff = (s_out - s_in) if not (np.isnan(s_in) or np.isnan(s_out)) else np.nan
    n_in = sum(1 for it in ins if not np.isnan(it[1]))
    n_out = sum(1 for it in out if not np.isnan(it[1]))
    return s_in, s_out, diff, n_in, n_out


def _intercept(x, y, w):
    """Intercept at x == 0 of a weighted least-squares line; nan if < 3 points or no spread."""
    if x.size < 3 or np.ptp(x) < 1e-9:
        return np.nan
    W = np.sqrt(w)
    A = np.vstack([np.ones_like(x), x]).T * W[:, None]
    coef, *_ = np.linalg.lstsq(A, y * W, rcond=None)
    return float(coef[0])


def rd_jump(items, d_cut, window=WINDOW):
    """Jump in separation at d_cut: intercept above minus below of a weighted line fitted each side.

    Returns nan if either side has < 3 usable items or no spread in difficulty.
    """
    def fit_side(side):
        x = np.array([it[0] - d_cut for it in side if not np.isnan(it[1])], float)
        y = np.array([it[1] for it in side if not np.isnan(it[1])], float)
        w = np.array([min(it[2], it[3]) for it in side if not np.isnan(it[1])], float)
        return _intercept(x, y, w)

    below = [it for it in items if d_cut - window < it[0] <= d_cut]
    above = [it for it in items if d_cut < it[0] <= d_cut + window]
    a_below, a_above = fit_side(below), fit_side(above)
    if np.isnan(a_below) or np.isnan(a_above):
        return np.nan
    return a_above - a_below


def gap_triples(items):
    """(difficulty, mean_conf - acc, n_rows) per item.

    Unlike separation, every item contributes, so this has power in the hardest tail
    where one class is rare.
    """
    out = []
    for d, _sepv, n1, n0, mean_conf in items:
        n = n1 + n0
        out.append((d, mean_conf - n1 / n, float(n)))
    return out


def _wmean(triples):
    num = sum(w * v for _, v, w in triples)
    den = sum(w for _, v, w in triples)
    return num / den if den > 0 else np.nan


def gap_in_out(items, d_cut, window=WINDOW):
    """Calibration-gap just-inside vs just-outside d_cut and their difference."""
    tr = gap_triples(items)
    ins = [t for t in tr if d_cut - window < t[0] <= d_cut]
    out = [t for t in tr if d_cut < t[0] <= d_cut + window]
    g_in, g_out = _wmean(ins), _wmean(out)
    diff = (g_out - g_in) if not (np.isnan(g_in) or np.isnan(g_out)) else np.nan
    return g_in, g_out, diff, len(ins), len(out)


def gap_rd_jump(items, d_cut, window=WINDOW):
    """Jump in the calibration gap at d_cut (weighted line fitted each side)."""
    tr = gap_triples(items)

    def fit_side(side):
        x = np.array([t[0] - d_cut for t in side], float)
        y = np.array([t[1] for t in side], float)
        w = np.array([t[2] for t in side], float)
        return _intercept(x, y, w)

    below = [t for t in tr if d_cut - window < t[0] <= d_cut]
    above = [t for t in tr if d_cut < t[0] <= d_cut + window]
    a_below, a_above = fit_side(below), fit_side(above)
    if np.isnan(a_below) or np.isnan(a_above):
        return np.nan
    return a_above - a_below


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args()

    rows = load(CSV_PATH)
    models = sorted(rows)

    print("# Within-African confidence separation across the positivity cutoff")
    print("# Benchmark: Belebele. African = TIER tiers 0/1/2; English = 'eng'.")
    print(f"# models ({len(models)}): {models}")
    print("# separation = mean(conf|correct) - mean(conf|incorrect), within African items only.")
    print("# d_cut = positivity cutoff (positivity_diagnostic.degrade); items with cross-fit")
    print("#         difficulty > d_cut are out of support (excluded from the matched null).")
    print(f"# window for in/out contrast = +/-{WINDOW:.2f} cross-fit-difficulty units.\n")

    per = {}
    for m in models:
        diff = crossfit_difficulty(rows, m)
        ids = sorted(set(rows[m]["eng"]) & set(rows[m]["afr"]))
        ac_y = np.array([corr for i in ids for _, corr in rows[m]["afr"][i]], float)
        a_afr = float(ac_y.mean())
        d_cut = degrade_cut(rows[m]["eng"], ids, diff, a_afr)
        items = afr_item_table(rows, m, diff)
        per[m] = dict(diff=diff, d_cut=d_cut, a_afr=a_afr, items=items)

    print("## 1. Within-African separation by cross-fit-difficulty bin (relative to d_cut)")
    print("#    Bins: [0,.25] (.25,.5] (.5,.75] (.75,1]. '*' marks the bin containing d_cut.")
    hdr = f"  {'model':24} {'aAfr':>5} {'d_cut':>6} | " + \
          " ".join(f"{lab:>11}" for lab in ["[0,.25]", "(.25,.5]", "(.5,.75]", "(.75,1]"])
    print(hdr)
    bin_edges = [0.0, 0.25, 0.5, 0.75, 1.0001]
    for m in models:
        items = per[m]["items"]
        d_cut = per[m]["d_cut"]
        cells = []
        for b in range(4):
            lo, hi = bin_edges[b], bin_edges[b + 1]
            sub = [it for it in items if lo <= it[0] < hi]
            s = weighted_sep(sub)
            mark = "*" if lo <= d_cut < hi else " "
            cells.append(f"{s:+.3f}{mark}" if not np.isnan(s) else "   nan ")
        print(f"  {m[:24]:24} {per[m]['a_afr']:.3f} {d_cut:6.3f} | " +
              " ".join(f"{c:>11}" for c in cells))

    print("\n## 2. Separation just inside vs just outside d_cut")
    print(f"#    in  = (d_cut-{WINDOW:.2f}, d_cut] (hardest retained / in-support)")
    print(f"#    out = (d_cut, d_cut+{WINDOW:.2f}] (just-excluded / out-of-support)")
    print(f"  {'model':24} {'sep_in':>8} {'sep_out':>8} {'out-in':>8} {'n_in':>5} {'n_out':>5}")
    sep_in_by_m, sep_out_by_m, diff_by_m = {}, {}, {}
    for m in models:
        s_in, s_out, d, n_in, n_out = insider_outsider(per[m]["items"], per[m]["d_cut"])
        sep_in_by_m[m] = s_in
        sep_out_by_m[m] = s_out
        diff_by_m[m] = d
        si = f"{s_in:+.3f}" if not np.isnan(s_in) else "  nan"
        so = f"{s_out:+.3f}" if not np.isnan(s_out) else "  nan"
        dd = f"{d:+.3f}" if not np.isnan(d) else "  nan"
        print(f"  {m[:24]:24} {si:>8} {so:>8} {dd:>8} {n_in:5d} {n_out:5d}")

    p_in, lo_in, hi_in = cluster_boot_ci(sep_in_by_m, args.n_boot)
    p_out, lo_out, hi_out = cluster_boot_ci(sep_out_by_m, args.n_boot)
    p_d, lo_d, hi_d = cluster_boot_ci(diff_by_m, args.n_boot)
    n_used = sum(1 for m in models if not np.isnan(diff_by_m[m]))
    print(f"\n  pooled (cluster bootstrap over {len(models)} models, "
          f"{n_used} with both sides populated):")
    print(f"    sep_in  (in-support, just <= d_cut) = {p_in:+.3f}  95% CI [{lo_in:+.3f},{hi_in:+.3f}]")
    print(f"    sep_out (out-of-support, just > d_cut) = {p_out:+.3f}  95% CI [{lo_out:+.3f},{hi_out:+.3f}]")
    print(f"    difference (out - in)               = {p_d:+.3f}  95% CI [{lo_d:+.3f},{hi_d:+.3f}]")

    print("\n## 3. Discontinuity statistic: RD jump in separation at d_cut")
    print(f"#    local weighted line each side within +/-{WINDOW:.2f}; jump = intercept_above - intercept_below.")
    print(f"  {'model':24} {'RD jump':>9}")
    rd_by_m = {}
    for m in models:
        j = rd_jump(per[m]["items"], per[m]["d_cut"])
        rd_by_m[m] = j
        print(f"  {m[:24]:24} {('%+.3f' % j) if not np.isnan(j) else '   nan':>9}")
    p_rd, lo_rd, hi_rd = cluster_boot_ci(rd_by_m, args.n_boot)
    n_rd = sum(1 for m in models if not np.isnan(rd_by_m[m]))
    print(f"\n  pooled RD jump (cluster bootstrap over models, {n_rd} usable) = "
          f"{p_rd:+.3f}  95% CI [{lo_rd:+.3f},{hi_rd:+.3f}]")

    print("\n## 4. Calibration functional: per-item gap = mean(conf) - accuracy")
    print("#    Same in/out windows and RD construction as sections 2-3; weight = rows/item.")
    print(f"  {'model':24} {'gap_in':>8} {'gap_out':>8} {'out-in':>8} {'RD jump':>9}")
    gdiff_by_m, grd_by_m = {}, {}
    for m in models:
        g_in, g_out, gd, _n_in, _n_out = gap_in_out(per[m]["items"], per[m]["d_cut"])
        gj = gap_rd_jump(per[m]["items"], per[m]["d_cut"])
        gdiff_by_m[m] = gd
        grd_by_m[m] = gj
        gi = f"{g_in:+.3f}" if not np.isnan(g_in) else "  nan"
        go = f"{g_out:+.3f}" if not np.isnan(g_out) else "  nan"
        gdd = f"{gd:+.3f}" if not np.isnan(gd) else "  nan"
        gjj = f"{gj:+.3f}" if not np.isnan(gj) else "  nan"
        print(f"  {m[:24]:24} {gi:>8} {go:>8} {gdd:>8} {gjj:>9}")
    pg_d, lo_gd, hi_gd = cluster_boot_ci(gdiff_by_m, args.n_boot)
    pg_rd, lo_grd, hi_grd = cluster_boot_ci(grd_by_m, args.n_boot)
    print(f"\n  pooled gap difference (out - in) = {pg_d:+.3f}  95% CI [{lo_gd:+.3f},{hi_gd:+.3f}]")
    print(f"  pooled gap RD jump               = {pg_rd:+.3f}  95% CI [{lo_grd:+.3f},{hi_grd:+.3f}]")


if __name__ == "__main__":
    main()
