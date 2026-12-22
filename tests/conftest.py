import numpy as np
import pandas as pd
import pytest

# linear velocity field (1/day): u = A x + B y, v = C x + D y
A, B, C, D = 0.01, 0.02, -0.005, 0.003
DIV, SHEAR, VORT = A + D, np.hypot(A - D, B + C), C - B


def make_trajectories(a=A, b=B, c=C, d=D):
    """Trajectories on a jittered grid that move by x(t) = (I + M t) x0, M = [[a, b], [c, d]],
    observed at irregular times. The velocity gradient of a step starting at t is
    M (I + M t)^-1 in the coordinates of that time; it equals M when M @ M = 0."""
    A, B, C, D = a, b, c, d
    rng = np.random.default_rng(0)
    gx, gy = np.meshgrid(np.arange(0, 160e3, 8e3), np.arange(0, 160e3, 8e3))
    x0 = gx.ravel() + rng.normal(0, 1e3, gx.size)
    y0 = gy.ravel() + rng.normal(0, 1e3, gx.size)
    u, v = A * x0 + B * y0, C * x0 + D * y0
    t0 = pd.Timestamp("2020-01-01")
    rows = []
    for k in range(x0.size):
        days = np.sort(rng.choice(np.arange(0, 5, 0.25), 8, replace=False))
        for d in days:
            rows.append((k, t0 + pd.Timedelta(days=d), x0[k] + u[k] * d, y0[k] + v[k] * d))
    return pd.DataFrame(rows, columns=["trajectory_id", "time", "x", "y"])


def expected_gradient(t_days, a=A, b=B, c=C, d=D):
    """(n, 4) ux, uy, vx, vy of steps starting at t_days (see make_trajectories)."""
    M = np.array([[a, b], [c, d]])
    G = np.array([M @ np.linalg.inv(np.eye(2) + M * t) for t in np.atleast_1d(t_days)])
    return G.reshape(-1, 4)


@pytest.fixture
def linear_trajectories():
    return make_trajectories()
