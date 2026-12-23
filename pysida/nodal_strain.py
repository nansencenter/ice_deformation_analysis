"""Strain rates and window-averaged strain rates on the nodes of trajectories.

Unlike the element-based code in pysida.lib, which gives one value per triangle,
here every observation of a trajectory (a node) gets its own strain rate: the
area-weighted mean of the velocity gradients of the triangles around it
(pysida.deformation.nodal_gradients), and their spread as an uncertainty.

Each trajectory step (two consecutive observations) belongs to exactly one pair
of observation times, so every pair is triangulated once:

  targets : trajectories for which (a, b) is a consecutive step -> receive a result
  support : ALL trajectories observed at both a and b, even if also observed in
            between -> used for triangulation

Input is a table of trajectories in the layout of pysida.trajectories
(trajectory_id, time, x, y). Units: x, y in m; time steps in days; all rates,
including the window averages, in 1/day.

Pipeline:
  compute_strain_rates -> mask_bad_rates -> windowed_strain
  -> pysida.trajectories.subset_at_time -> pysida.point_raster.rasterise / pysida.animation
"""
import numpy as np
import pandas as pd

from pysida.deformation import (GRAD, GRAD_STD, MAX_EDGE, MIN_ANGLE, invariants, isolated_points,
                                nodal_gradients)
from pysida.trajectories import TRAJ, TIME, X, Y

# Strain-rate invariants (1/day) written by compute_strain_rates
RATE_VARS = ["div", "shear", "vort", "total"]
# Invariants of the window-averaged velocity gradients (1/day) written by windowed_strain
STRAIN_VARS = ["strain_div", "strain_shear", "strain_vort", "strain_total"]


def compute_strain_rates(df, traj=TRAJ, x=X, y=Y, time=TIME, max_edge=MAX_EDGE,
                         min_angle=MIN_ANGLE, min_dt=0.0, max_dt=np.inf, max_misfit=None):
    """One strain rate per trajectory step, stored on the row where the step ENDS.

    max_edge (m), min_angle (deg): triangle quality limits (pysida.deformation.good_triangles)
    min_dt, max_dt (days): steps outside this range are left as NaN
    max_misfit (m): filter of wrong matches. Steps in which a point moves more than this
        differently from its neighbours (see pysida.deformation.isolated_points) are left as
        NaN and do not enter the rates of the neighbours. The number of these steps is stored
        in attrs["n_isolated"]. None: no filter
    Numeric time must be in days.

    Returns a copy of df sorted by trajectory and time with the columns
    image_id (index of the observation time), dt (days), n_tri, ux, uy, vx, vy,
    their *_std, and div, shear, vort, total (1/day).
    """
    d = df.dropna(subset=[traj, x, y, time]).drop_duplicates([traj, time])
    d = d.sort_values([traj, time], kind="stable").reset_index(drop=True)
    # each unique time is one "image"; img is the image number of every row
    times, img = np.unique(d[time].to_numpy(), return_inverse=True)
    if np.issubdtype(times.dtype, np.datetime64):
        days = (times - times[0]) / np.timedelta64(1, "D")
    else:
        days = times.astype(float) - times[0]
    tid = pd.factorize(d[traj])[0]
    X_, Y_ = d[x].to_numpy(float), d[y].to_numpy(float)

    # rows of each image, ordered by trajectory
    order = np.lexsort((tid, img))
    rows_of = np.split(order, np.cumsum(np.bincount(img, minlength=len(times)))[:-1])

    # consecutive steps, grouped by image pair
    end = np.flatnonzero(tid[1:] == tid[:-1]) + 1
    dt = np.full(len(d), np.nan)
    dt[end] = days[img[end]] - days[img[end - 1]]
    end = end[(dt[end] >= min_dt) & (dt[end] <= max_dt)]
    key = img[end - 1].astype(np.int64) * len(times) + img[end]
    o = np.argsort(key, kind="stable")
    end = end[o]
    pairs, first = np.unique(key[o], return_index=True)

    G, S, cnt = np.full((len(d), 4), np.nan), np.full((len(d), 4), np.nan), np.zeros(len(d), int)
    n_isolated = 0
    for pair, target in zip(pairs, np.split(end, first[1:])):
        a, b = divmod(pair, len(times))
        ra, rb = rows_of[a], rows_of[b]
        # support: trajectories present on both images
        common, ia, ib = np.intersect1d(tid[ra], tid[rb], assume_unique=True, return_indices=True)
        ra, rb = ra[ia], rb[ib]
        if max_misfit is not None:
            keep = ~isolated_points(X_[ra], Y_[ra], X_[rb], Y_[rb], max_misfit, max_edge)
            common, ra, rb = common[keep], ra[keep], rb[keep]
            kept = np.isin(tid[target], common)
            n_isolated += np.count_nonzero(~kept)
            target = target[kept]
        g, c, sd = nodal_gradients(X_[ra], Y_[ra], X_[rb], Y_[rb], days[b] - days[a], max_edge, min_angle)
        pos = np.searchsorted(common, tid[target])
        G[target], S[target], cnt[target] = g[pos], sd[pos], c[pos]

    d["image_id"], d["dt"], d["n_tri"] = img, dt, cnt
    d[GRAD] = G
    d[GRAD_STD] = S
    for name, val in zip(RATE_VARS, invariants(*G.T)):
        d[name] = val
    d.attrs.update(n_pairs=len(pairs), n_isolated=n_isolated, traj=traj)
    return d


def gradient_std(df):
    """Norm of the standard deviations of the four velocity gradients of each row (1/day)."""
    s = df[GRAD_STD]
    return np.hypot(np.hypot(s["ux_std"], s["uy_std"]), np.hypot(s["vx_std"], s["vy_std"]))


def gradient_snr(df, mode="min"):
    """Signal-to-noise ratio of the velocity gradients of each row.

    mode="min":  smallest |g| / g_std over the four components
    mode="norm": |grad| / gradient_std
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        if mode == "min":
            ratios = np.abs(df[GRAD].to_numpy()) / df[GRAD_STD].to_numpy()
            return pd.Series(ratios.min(axis=1), index=df.index)
        if mode == "norm":
            g = df[GRAD]
            norm = np.hypot(np.hypot(g["ux"], g["uy"]), np.hypot(g["vx"], g["vy"]))
            return norm / gradient_std(df)
    raise ValueError(f"unknown snr mode: {mode}")


def mask_bad_rates(rates, min_n_tri=3, min_dt=0.04, min_snr=0.05, max_std=2.0, snr_mode="min"):
    """Copy of `rates` with gradients and rate invariants set to NaN where a rate fails ANY criterion:

    n_tri <= min_n_tri, dt <= min_dt (days), snr <= min_snr, gradient_std >= max_std (1/day).
    Row order and attrs are kept, so the result can go straight to windowed_strain.
    The number of masked rows is stored in attrs["n_masked"].
    """
    d = rates.copy()
    bad = ((d["n_tri"] <= min_n_tri) | (d["dt"] <= min_dt)
           | (gradient_snr(d, snr_mode) <= min_snr) | (gradient_std(d) >= max_std))
    bad &= d["ux"].notna()  # count only rows that had a rate
    d.loc[bad, GRAD + RATE_VARS] = np.nan
    d.attrs["n_masked"] = int(bad.sum())
    return d


def windowed_strain(d, window=3.0, min_coverage=0.5, traj=None):
    """Mean strain rate (1/day) in a centred window (days) at every observation.

    d: output of compute_strain_rates (or mask_bad_rates), in the same row order.
    The integral of a piecewise-constant rate is piecewise linear, so the window is a
    difference of two interpolated cumulative values. Steps that straddle a window
    edge contribute in proportion to their overlap. The integral is divided by the time
    with valid rates (coverage * window), so gaps do not bias the mean towards zero.
    Where less than min_coverage of the window has valid rates, the result is NaN.
    The gradients are averaged before the invariants are computed, so opposite
    deformation within the window cancels.

    Overwrites ux, uy, vx, vy with their window means and adds their invariants
    strain_div, strain_shear, strain_vort, strain_total, and coverage. The *_std columns
    and div, shear, vort, total still describe the single step ending at each row.
    Do not pass the output back in: it would be averaged twice.
    """
    d = d.copy()
    tid = pd.factorize(d[traj or d.attrs.get("traj", TRAJ)])[0]
    start = np.r_[True, tid[1:] != tid[:-1]]
    first = np.flatnonzero(start)
    last = np.r_[first[1:], len(d)] - 1

    dt = np.where(start, 0.0, d["dt"].to_numpy())
    c = np.cumsum(dt)
    t = c - c[first][tid]  # days since trajectory start
    good = d["ux"].notna().to_numpy() & ~start
    inc = np.where(good[:, None], d[GRAD].to_numpy() * dt[:, None], 0.0)
    cum = np.cumsum(np.column_stack([inc, np.where(good, dt, 0.0)]), axis=0)

    # shift trajectories apart on one axis so that a single np.interp serves all
    off = tid * (t.max() + 1.0)
    lo = np.maximum(t - window / 2, 0.0) + off
    hi = np.minimum(t + window / 2, t[last][tid]) + off
    W = np.column_stack([np.interp(hi, t + off, col) - np.interp(lo, t + off, col) for col in cum.T])
    cover = W[:, 4] / window
    ok = (cover >= min_coverage) & (cover > 0)
    E = np.full((len(d), 4), np.nan)
    E[ok] = W[ok, :4] / W[ok, 4:]
    d[GRAD] = E
    for name, val in zip(STRAIN_VARS, invariants(*E.T)):
        d[name] = val
    d["coverage"] = cover
    return d
