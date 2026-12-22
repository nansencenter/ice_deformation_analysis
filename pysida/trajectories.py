"""Trajectories of ice points from any source in one table layout, and subsetting in time.

Standard layout (one row per observation of a point):
    trajectory_id : identifier of the tracked point
    time          : tz-naive UTC datetime64
    x, y          : projected coordinates (m)
Rows are sorted by trajectory_id, then time, with one row per (trajectory_id, time).

Adapters convert source tables to this layout:
    from_limosat          LimoSat points (trajectory_id, time (UTC), x_m, y_m)
    from_nextsim_drifters neXtSIM virtual drifters (trajectory_id, time, x, y)
    from_rgps             RGPS / Sentinel-1 tables of pysida.lib.dataframe_from_csv (i, g, d, x, y, q)
"""
import numpy as np
import pandas as pd

TRAJ, TIME, X, Y = "trajectory_id", "time", "x", "y"


def standardise(df, traj=TRAJ, time=TIME, x=X, y=Y, keep=None):
    """Copy of df in the standard layout.

    Renames the columns, converts time to tz-naive UTC, drops rows with missing
    values and duplicate (trajectory, time), and sorts by trajectory and time.
    keep: other columns to carry over (default: all other columns).
    """
    names = {traj: TRAJ, time: TIME, x: X, y: Y}
    cols = list(names) + ([c for c in df.columns if c not in names] if keep is None else list(keep))
    d = df[cols].rename(columns=names)
    t = pd.to_datetime(d[TIME])
    if t.dt.tz is not None:
        t = t.dt.tz_convert("UTC").dt.tz_localize(None)
    d[TIME] = t
    d = d.dropna(subset=[TRAJ, TIME, X, Y]).drop_duplicates([TRAJ, TIME])
    return d.sort_values([TRAJ, TIME], kind="stable").reset_index(drop=True)


def from_limosat(points, keep=()):
    """LimoSat points (limosat_analysis read_points) -> standard layout."""
    return standardise(points, traj="trajectory_id", time="time", x="x_m", y="y_m", keep=keep)


def from_nextsim_drifters(df, keep=()):
    """neXtSIM virtual drifters (trajectory_id, time, x, y) -> standard layout."""
    return standardise(df, keep=keep)


def from_rgps(df, max_q=None, keep=("i", "q")):
    """RGPS / Sentinel-1 table (i: image, g: point id, d: date, x, y, q: quality flag) -> standard layout.

    max_q: keep only rows with q <= max_q (None keeps all).
    """
    if max_q is not None:
        df = df[df["q"] <= max_q]
    keep = [k for k in keep if k in df.columns]
    return standardise(df, traj="g", time="d", x="x", y="y", keep=keep)


def in_bbox(df, x=X, y=Y, bbox=None):
    """Rows of df inside bbox = (xmin, xmax, ymin, ymax); None means no filter."""
    if bbox is None:
        return df
    xmin, xmax, ymin, ymax = bbox
    return df[(df[x] >= xmin) & (df[x] <= xmax) & (df[y] >= ymin) & (df[y] <= ymax)]


def last_points(df, t_start, t_end, traj=TRAJ, time=TIME):
    """Last row (by time) of each trajectory that has a row with time in [t_start, t_end)."""
    in_period = df[(df[time] >= t_start) & (df[time] < t_end)]
    return in_period.sort_values(time, kind="stable").groupby(traj).tail(1).reset_index(drop=True)


def interpolate_to_time(df, t, variables, traj=TRAJ, time=TIME):
    """Each variable linearly interpolated to time t for every trajectory that spans t.

    Uses the last row before t and the first row at or after t of each trajectory.
    Returns a frame with columns traj, variables and time (= t).
    """
    variables = list(variables)
    pts = df[[traj, time] + variables].sort_values([traj, time], kind="stable")
    before = pts[pts[time] < t].groupby(traj).tail(1)
    after = pts[pts[time] >= t].groupby(traj).head(1)
    pair = before.merge(after, on=traj, suffixes=("_0", "_1"))
    t0, t1 = pair[f"{time}_0"], pair[f"{time}_1"]
    span, num = (t1 - t0).to_numpy(), (t - t0).to_numpy()
    if np.issubdtype(span.dtype, np.timedelta64):
        span, num = span / np.timedelta64(1, "s"), num / np.timedelta64(1, "s")
    span, num = span.astype(float), num.astype(float)
    w = np.divide(num, span, out=np.zeros_like(num), where=span > 0)
    out = pd.DataFrame({traj: pair[traj].to_numpy()})
    for col in variables:
        v0, v1 = pair[f"{col}_0"].to_numpy(float), pair[f"{col}_1"].to_numpy(float)
        out[col] = v0 + w * (v1 - v0)
    out[time] = t
    return out


def subset_at_time(df, t, variables, method="interp", window=None, x=X, y=Y,
                   traj=TRAJ, time=TIME, bbox=None, skip_nan=False):
    """One row per trajectory at time t, with x, y and `variables`.

    method="interp": variables linearly interpolated to t (interpolate_to_time)
    method="last":   last point of each trajectory in [t, t + window)
    skip_nan: drop rows with NaN in the variables BEFORE subsetting, so that interpolation
              bridges missing values; rows with NaN results are always dropped afterwards
    bbox: (xmin, xmax, ymin, ymax) filter applied to the result
    """
    if isinstance(variables, str):
        variables = [variables]
    variables = [x, y] + [v for v in variables if v not in (x, y)]
    if skip_nan:
        df = df.dropna(subset=variables)
    if method == "interp":
        out = interpolate_to_time(df, t, variables, traj=traj, time=time)
    elif method == "last":
        if window is None:
            raise ValueError('method="last" needs a window')
        out = last_points(df, t, t + window, traj=traj, time=time)[[traj, time] + variables]
    else:
        raise ValueError(f"unknown method: {method}")
    out = out.dropna(subset=variables)
    return in_bbox(out, x, y, bbox).reset_index(drop=True)


def frame_times(df, step, window=None, time=TIME, start=None, stop=None):
    """Times every `step` from the first full day of df (or `start`).

    Without window: up to the last observation (or `stop`).
    With window: the period [t, t + window) must end within the data.
    """
    t = df[time].min().floor("D") if start is None else start
    t_max = df[time].max() if stop is None else stop
    span = pd.Timedelta(0) if window is None else window
    times = []
    while t + span <= t_max:
        times.append(t)
        t += step
    return times
