import numpy as np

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
    s = ns.windowed_strain(r, window=1.0, min_coverage=1.0)
    full = s["coverage"] >= 1 - 1e-9
    assert full.sum() > 0
    # constant rate * full 1-day window -> strain equals the rate in 1/day
    assert np.allclose(s.loc[full, "strain_div"], 0, atol=1e-12)
    assert np.allclose(s.loc[full, "strain_shear"], b)
    assert np.allclose(s.loc[full, "strain_vort"], -b)
    assert s.loc[~full & (s["coverage"] < 1.0), "strain_div"].isna().all()
