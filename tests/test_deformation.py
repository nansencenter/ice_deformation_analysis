import numpy as np
from scipy.spatial import Delaunay

from pysida import deformation as dfm
from conftest import A, B, C, D, DIV, SHEAR, VORT


def test_invariants_formula():
    rng = np.random.default_rng(1)
    ux, uy, vx, vy = rng.normal(size=(4, 50))
    div, shear, vort, total = dfm.invariants(ux, uy, vx, vy)
    # definitions of the former pysida.lib.get_deformation (e1, e2, e3)
    assert np.allclose(div, ux + vy)
    assert np.allclose(shear, np.hypot(ux - vy, uy + vx))
    assert np.allclose(vort, vx - uy)
    assert np.allclose(total, np.hypot(div, shear))


def test_good_triangles():
    x = np.array([0, 10e3, 0, 50e3, 100e3, 200e3, 0.])
    y = np.array([0, 0, 10e3, 0, 1e3, 0, 0.5e3])
    tri = np.array([[0, 1, 2],     # right isosceles, 10 km: good
                    [0, 3, 2],     # 50 km edge: too long
                    [3, 4, 5]])    # very flat: small angle
    ok = dfm.good_triangles(x, y, tri, max_edge=20e3, min_angle=10)
    assert ok.tolist() == [True, False, False]
    assert dfm.good_triangles(x, y, tri, max_edge=None, min_angle=None).all()
    _, edges, sin_min = dfm.triangle_geometry(x, y, tri[:1])
    assert np.isclose(np.degrees(np.arcsin(sin_min[0])), 45)
    assert np.allclose(edges[0], [10e3, 10e3, 10e3 * 2**0.5])


def _field():
    rng = np.random.default_rng(2)
    x, y = rng.uniform(0, 100e3, (2, 300))
    return x, y, A * x + B * y, C * x + D * y


def test_element_gradients_linear_field():
    x, y, u, v = _field()
    tri = Delaunay(np.column_stack([x, y])).simplices
    tri = tri[dfm.good_triangles(x, y, tri, 30e3, 5)]
    ux, uy, vx, vy = dfm.element_gradients(x, y, u, v, tri)
    for got, exp in zip((ux, uy, vx, vy), (A, B, C, D)):
        assert np.allclose(got, exp)


def test_nodal_gradients_linear_field():
    x, y, u, v = _field()
    dt = 2.0
    g, n, sd = dfm.nodal_gradients(x, y, x + u * dt, y + v * dt, dt, max_edge=30e3, min_angle=5)
    has = n > 0
    assert has.mean() > 0.95
    assert np.allclose(g[has], [A, B, C, D])
    assert np.allclose(sd[has], 0, atol=1e-12)
    assert np.isnan(g[~has]).all()
    div, shear, vort, _ = dfm.invariants(*g[has].T)
    assert np.allclose(div, DIV) and np.allclose(shear, SHEAR) and np.allclose(vort, VORT)


def test_nodal_gradients_degenerate():
    g, n, sd = dfm.nodal_gradients(np.arange(5.), np.zeros(5), np.arange(5.), np.zeros(5), 1.0)
    assert np.isnan(g).all() and (n == 0).all()


def _blocks():
    """Points on a jittered 8 km grid; the block x > 60 km slides 3 km northwards along the crack."""
    rng = np.random.default_rng(3)
    gx, gy = np.meshgrid(np.arange(0, 120e3, 8e3), np.arange(0, 120e3, 8e3))
    x, y = gx.ravel() + rng.normal(0, 500, gx.size), gy.ravel() + rng.normal(0, 500, gx.size)
    return x, y, np.full(x.size, 5e3), np.where(x > 60e3, 3e3, 0.)


def test_isolated_points_keeps_cracks():
    x, y, u, v = _blocks()
    assert not dfm.isolated_points(x, y, x + u, y + v, max_misfit=1000).any()


def test_isolated_points_finds_wrong_matches():
    x, y, u, v = _blocks()
    inside = np.flatnonzero((x > 10e3) & (x < 100e3) & (y > 10e3) & (y < 100e3))
    wrong = inside[[5, 40, 75]]  # far from each other
    u[wrong] += 4e3
    mask = dfm.isolated_points(x, y, x + u, y + v, max_misfit=1000)
    assert np.flatnonzero(mask).tolist() == wrong.tolist()  # and none of their neighbours
    assert not dfm.isolated_points(x, y, x + u, y + v, max_misfit=5000).any()


def test_isolated_points_needs_neighbours():
    x = np.array([0, 10e3, 0, 200e3, 210e3])
    y = np.array([0, 0, 10e3, 0, 0.])
    u = np.array([0, 0, 0, 0, 9e3])
    assert not dfm.isolated_points(x, y, x + u, y, max_misfit=1000).any()      # too few neighbours
    assert not dfm.isolated_points(x[:3], y[:3], x[:3], y[:3], 1000).any()
    line = np.arange(5.)
    assert not dfm.isolated_points(line, 0 * line, line, 0 * line, 1000).any()  # collinear
