import numpy as np
import pandas as pd

from pysida import nodal_strain as ns
from pysida.deformation import GRAD, invariants
from conftest import make_trajectories, expected_gradient


def test_rates_linear_field(linear_trajectories):
    r = ns.compute_strain_rates(linear_trajectories, max_edge=30e3)
    ok = r["shear"].notna()
    assert ok.sum() > 0.8 * (r["dt"].notna()).sum()
    # step start time (days since the first observation) of every rate
    t_end = (r["time"] - r["time"].min()).dt.total_seconds() / 86400
    expected = expected_gradient((t_end - r["dt"])[ok].to_numpy())
    assert np.allclose(r.loc[ok, GRAD].to_numpy(), expected)
    for name, val in zip(ns.RATE_VARS, invariants(*expected.T)):
        assert np.allclose(r.loc[ok, name], val)
    # rate stored on the row where the step ends: first rows of trajectories have no rate
    first = ~r["trajectory_id"].duplicated()
    assert r.loc[first, "shear"].isna().all()


def test_mask_bad_rates_or_logic(linear_trajectories):
    r = ns.compute_strain_rates(linear_trajectories, max_edge=30e3)
    has = r["ux"].notna()
    r.loc[r.index[has][:5], "n_tri"] = 0
    off = dict(min_n_tri=0, min_dt=0, min_snr=-1, max_std=np.inf)
    m = ns.mask_bad_rates(r, **off)
    assert m.attrs["n_masked"] == 5
    assert m.loc[r.index[has][:5], ns.RATE_VARS].isna().all().all()
    assert m["ux"].notna().sum() == has.sum() - 5
    m2 = ns.mask_bad_rates(r, **{**off, "min_dt": 100})
    assert m2["ux"].notna().sum() == 0


def test_windowed_strain_constant_rate():
    # pure shear u = b y: the gradient is constant in time
    b = 0.02
    r = ns.compute_strain_rates(make_trajectories(0, b, 0, 0), max_edge=30e3)
    # the mean of a constant rate is that rate, whatever the window and the coverage
    for window in (0.5, 1.0, 2.0):
        for min_coverage in (0.0, 0.3, 1.0):
            s = ns.windowed_strain(r, window=window, min_coverage=min_coverage)
            ok = (s["coverage"] >= min_coverage) & (s["coverage"] > 0)
            assert np.allclose(s.loc[ok, "strain_div"], 0, atol=1e-12)
            assert np.allclose(s.loc[ok, "strain_shear"], b)
            assert np.allclose(s.loc[ok, "strain_vort"], -b)
            assert np.allclose(s.loc[ok, GRAD].to_numpy(), [0, b, 0, 0], atol=1e-12)
            assert s.loc[~ok, GRAD + ns.STRAIN_VARS].isna().all().all()
    s = ns.windowed_strain(r, window=1.0, min_coverage=0.3)
    assert (s["coverage"] >= 1 - 1e-9).any()
    assert s["coverage"].between(0.3, 0.99).any()  # partial windows are exercised


def test_windowed_strain_overwrites_gradients(linear_trajectories):
    # gradients vary in time, so window means differ from the per-step values
    r = ns.compute_strain_rates(linear_trajectories, max_edge=30e3)
    before = r.copy()
    s = ns.windowed_strain(r, window=2.0)
    assert r.equals(before)  # input is untouched
    ok = s["strain_div"].notna() & r["ux"].notna()
    assert not np.allclose(s.loc[ok, GRAD], r.loc[ok, GRAD])
    for name, val in zip(ns.STRAIN_VARS, invariants(*s[GRAD].to_numpy().T)):
        assert np.allclose(s[name], val, equal_nan=True)
    assert s[ns.RATE_VARS + ns.GRAD_STD].equals(r[ns.RATE_VARS + ns.GRAD_STD])


def test_wrong_match_filter(linear_trajectories):
    good = ns.compute_strain_rates(linear_trajectories, max_edge=30e3)
    # no wrong matches: the filter changes nothing
    same = ns.compute_strain_rates(linear_trajectories, max_edge=30e3, max_misfit=5e3)
    assert same.attrs["n_isolated"] == 0 and same.equals(good)

    # one wrong position in the middle of the grid spoils the two steps before and after it
    bad = linear_trajectories.copy()
    row = bad.index[bad["trajectory_id"] == 210][3]
    bad.loc[row, "x"] += 9e3
    spoiled = ns.compute_strain_rates(bad, max_edge=30e3)
    clean = ns.compute_strain_rates(bad, max_edge=30e3, max_misfit=5e3)
    pd.testing.assert_index_equal(clean.index, good.index)
    changed = lambda r: ~np.isclose(r[GRAD], good[GRAD], equal_nan=True).all(axis=1)
    lost = clean["ux"].isna() & good["ux"].notna()
    assert clean.attrs["n_isolated"] == 2
    assert set(clean.loc[lost, "trajectory_id"]) == {210}
    assert changed(spoiled).sum() > 5            # the neighbours are affected without the filter
    assert not changed(clean)[~lost].any()       # and get the right rates with it
