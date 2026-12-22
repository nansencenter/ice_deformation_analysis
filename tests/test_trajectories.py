import numpy as np
import pandas as pd
import pytest

from pysida import trajectories as tr


def test_adapters_standard_layout():
    t = pd.to_datetime(["2020-01-01 01:00", "2020-01-01 00:00"])
    lim = pd.DataFrame({"trajectory_id": [1, 1], "time": t.tz_localize("UTC"),
                        "x_m": [1.0, 2.0], "y_m": [3.0, 4.0], "other": [0, 0]})
    out = tr.from_limosat(lim)
    assert list(out.columns) == ["trajectory_id", "time", "x", "y"]
    assert out["time"].dt.tz is None and out["time"].is_monotonic_increasing
    assert out["x"].tolist() == [2.0, 1.0]

    rgps = pd.DataFrame({"i": [0, 1, 1], "g": [5, 5, 6], "d": t.append(t[:1]),
                         "x": [0., 1., 2.], "y": [0., 1., 2.], "q": [0, 3, 0]})
    out = tr.from_rgps(rgps, max_q=1)
    assert set(out.columns) == {"trajectory_id", "time", "x", "y", "i", "q"}
    assert len(out) == 2

    ns = pd.DataFrame({"time": t, "x": [0., 1.], "y": [0., 1.], "trajectory_id": [3, 3]})
    assert list(tr.from_nextsim_drifters(ns).columns) == ["trajectory_id", "time", "x", "y"]


def test_interpolate_linear(linear_trajectories):
    df = linear_trajectories
    t = pd.Timestamp("2020-01-01") + pd.Timedelta(days=2.1)
    out = tr.interpolate_to_time(df, t, ["x", "y"])
    # x is linear in time, so interpolation reproduces it exactly
    for _, row in out.sample(20, random_state=0).iterrows():
        g = df[df.trajectory_id == row.trajectory_id]
        tt = (g.time - g.time.iloc[0]).dt.total_seconds() / 86400
        slope = np.polyfit(tt, g.x, 1)
        assert np.isclose(row.x, np.polyval(slope, (t - g.time.iloc[0]).total_seconds() / 86400))
    assert (out["time"] == t).all()


def test_interpolate_zero_span():
    df = pd.DataFrame({"trajectory_id": [1, 1], "time": [0.0, 1.0], "x": [0.0, 10.0], "y": [0.0, 0.0]})
    out = tr.interpolate_to_time(df, 0.25, ["x"])
    assert np.isclose(out["x"].iloc[0], 2.5)


def test_last_points_and_subset(linear_trajectories):
    df = linear_trajectories
    t0, t1 = pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-02")
    lp = tr.last_points(df, t0, t1)
    expected = df[(df.time >= t0) & (df.time < t1)].groupby("trajectory_id").time.max()
    assert (lp.set_index("trajectory_id").time == expected[lp.trajectory_id].to_numpy()).all()

    sub = tr.subset_at_time(df.assign(v=1.0), t0, "v", method="last", window=pd.Timedelta(days=1),
                            bbox=(0, 50e3, 0, 50e3))
    assert sub.x.max() <= 50e3 and set(sub.columns) >= {"x", "y", "v"}
    with pytest.raises(ValueError):
        tr.subset_at_time(df, t0, "x", method="last")


def test_frame_times(linear_trajectories):
    times = tr.frame_times(linear_trajectories, pd.Timedelta(days=1), window=pd.Timedelta(days=2))
    assert times[0] == pd.Timestamp("2020-01-01")
    assert times[-1] + pd.Timedelta(days=2) <= linear_trajectories.time.max()
