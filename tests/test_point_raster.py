import numpy as np
import pandas as pd

from pysida import point_raster as pr
from pysida.deformation import GRAD_STD


def _points():
    df = pd.DataFrame({"x": [5e3, 6e3, 15e3, np.nan], "y": [5e3, 5e3, 5e3, 0], "v": [1.0, 3.0, 2.0, 9.0]})
    df[GRAD_STD] = [[0, 0, 0, 0], [0.02, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    return df


def test_grid():
    g = pr.make_grid([0, 25e3], [0, 5e3], 10e3)
    assert g.res == 10e3 and g.shape == (2, 4)
    assert g.extent == [0, 40e3, 0, 20e3]


def test_rasterise_plain_and_weighted():
    df = _points()
    g = pr.make_grid(df.x, df.y, 10e3)
    m, c = pr.rasterise(df, "v", g)
    assert np.isclose(m["v"][0, 0], 2.0) and c["v"].sum() == 3
    m, c = pr.rasterise(df, "v", g, weight="inv_var")  # floor 0.01: weights 1e4 and 2500
    assert np.isclose(m["v"][0, 0], 1.4) and c["v"].sum() == 3
    m, c = pr.rasterise(df, "v", g, weight="inv_var", min_sigma=None)  # zero sigma dropped
    assert np.isclose(m["v"][0, 0], 3.0) and np.isnan(m["v"][0, 1])


def test_observation_weights():
    w = pr.observation_weights([0, 0.005, 0.02, np.nan], "inv_var")
    assert np.allclose(w[:3], [1e4, 1e4, 2500]) and np.isnan(w[3])
    assert np.allclose(pr.observation_weights([0, 1], None), 1)


def test_fill_gaps():
    a = np.full((9, 9), np.nan)
    a[4, 4] = 1
    f = pr.fill_gaps(a, 2)
    assert np.isnan(a[4, 6])  # input untouched
    assert f[4, 6] == 1 and np.isnan(f[4, 7]) and np.isnan(f[0, 0])
