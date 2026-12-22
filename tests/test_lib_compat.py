"""Element-based code in pysida.lib: units (1/day), names and loading of old files."""
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

from pysida.lib import (GetSatPairs, Defor, Pair, PairFilter, get_deformation, get_deformation_from_pair,
                        get_triangulation, DAY_SECONDS)
from pysida.deformation import good_triangles
from conftest import A, B, C, D, DIV, SHEAR, VORT


def _pair():
    rng = np.random.default_rng(3)
    x0, y0 = rng.uniform(0, 100e3, (2, 200))
    days = 3.0
    x1, y1 = x0 + (A * x0 + B * y0) * days, y0 + (C * x0 + D * y0) * days
    t, a, p, r = get_triangulation(x0, y0)
    g = good_triangles(x0, y0, t, 30e3, 5)
    d0 = pd.Timestamp("2020-01-01")
    return Pair(x0=x0, y0=y0, x1=x1, y1=y1, d0=d0, d1=d0 + pd.Timedelta(days=days), t=t, a=a, p=p, g=g)


def test_element_deformation_in_per_day():
    p = _pair()
    d = get_deformation_from_pair(p)
    assert np.allclose(d.div[p.g], DIV, rtol=1e-4)
    assert np.allclose(d.shear[p.g], SHEAR, rtol=1e-4)
    assert np.allclose(d.vort[p.g], VORT, rtol=1e-4)
    assert np.allclose(d.total, np.hypot(d.div, d.shear))
    div, shear, vort = get_deformation(d.ux, d.uy, d.vx, d.vy)
    assert np.allclose(div, d.div)


def test_legacy_defor_unpickle_and_alias(tmp_path):
    old = Defor.__new__(Defor)
    e = np.array([1e-6, 2e-6], np.float32)
    old.__dict__.update(e1=e, e2=2 * e, e3=3 * e, ux=e, uy=e, vx=e, vy=e)  # old layout, 1/s
    new = pickle.loads(pickle.dumps(old))
    assert np.allclose(new.div, e * DAY_SECONDS) and np.allclose(new.vort, 3 * e * DAY_SECONDS)
    assert np.allclose(new.ux, e * DAY_SECONDS)
    assert "e1" not in new.__dict__
    with pytest.warns(DeprecationWarning):
        assert np.allclose(new.e2, 2 * e)  # old name, old units

    # same through np.savez / np.load, as the *_defor.npz files
    f = tmp_path / "x_defor.npz"
    np.savez(f, defor=[old, old])
    with np.load(f, allow_pickle=True) as ds:
        loaded = ds["defor"]
    assert np.allclose(loaded[0].shear, 2 * e * DAY_SECONDS)


def test_new_defor_roundtrip():
    d = Defor(div=np.ones(2), shear=np.ones(2), vort=np.ones(2))
    d2 = pickle.loads(pickle.dumps(d))
    assert np.allclose(d2.div, 1)


def test_pair_filter_criteria():
    p = _pair()
    d = get_deformation_from_pair(p)
    with pytest.raises(ValueError):
        PairFilter([p], [d], min_ap_ratio=0.1)
    pf = PairFilter([p], [d], resolution=10e3, min_time_diff=1, max_time_diff=5, window="5D",
                    min_dist=0, min_drift=0, max_drift=0, min_tri_size=1, max_edge=15e3, min_angle=25)
    assert pf.max_edge == 15e3 and pf.min_angle == 25
    out = pf.filter(pd.Timestamp("2020-01-02"))
    assert len(out) == 1
    expected = good_triangles(p.x0, p.y0, p.t, 15e3, 25) & (np.abs(p.a) >= 10e3 ** 2 / 15)
    assert (out[0].g == expected).all()


def test_old_triangle_kwargs_rejected():
    with pytest.raises(ValueError):
        GetSatPairs(pd.DataFrame(), r_min=0.12)
