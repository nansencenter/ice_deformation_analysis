"""Rasterise scattered point values (e.g. nodal strain) on a regular grid.

Each pixel gets the weighted mean of the observations inside it. Weights can come from
the uncertainty of the velocity gradients (pysida.nodal_strain.gradient_std).
"""
from typing import NamedTuple

import numpy as np
from scipy.ndimage import distance_transform_edt

from pysida.deformation import GRAD_STD
from pysida.trajectories import X, Y

# Default noise floor of the gradient std (1/day) for weighting: about the 5-10th percentile
# of the gradient std of QC'd LimoSat rates (Dec 2019). Nodes with one triangle have std = 0.
MIN_SIGMA = 0.01


class Grid(NamedTuple):
    """Regular raster grid defined by its pixel edges (m)."""
    x_edges: np.ndarray
    y_edges: np.ndarray

    @property
    def res(self):
        return self.x_edges[1] - self.x_edges[0]

    @property
    def nx(self):
        return len(self.x_edges) - 1

    @property
    def ny(self):
        return len(self.y_edges) - 1

    @property
    def shape(self):
        return self.ny, self.nx

    @property
    def extent(self):
        """[left, right, bottom, top] for imshow (m)."""
        return [self.x_edges[0], self.x_edges[-1], self.y_edges[0], self.y_edges[-1]]

    @property
    def centres(self):
        """Pixel-centre coordinates (x, y)."""
        return self.x_edges[:-1] + self.res / 2, self.y_edges[:-1] + self.res / 2


def make_grid(x, y, res, bbox=None):
    """Grid with pixels of `res` m covering all finite (x, y), optionally only those inside bbox.

    Build it once from the whole dataset so that pixels do not move between frames.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if bbox is not None:
        xmin, xmax, ymin, ymax = bbox
        ok &= (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
    x, y = x[ok], y[ok]
    x_edges = np.arange(np.floor(x.min() / res) * res, x.max() + 2 * res, res)
    y_edges = np.arange(np.floor(y.min() / res) * res, y.max() + 2 * res, res)
    return Grid(x_edges, y_edges)


def observation_weights(sigma, mode=None, min_sigma=MIN_SIGMA):
    """Weight of each observation from its gradient std: None -> 1, "std" -> sigma,
    "inv_std" -> 1/sigma, "inv_var" -> 1/sigma**2.

    min_sigma: noise floor; sigma is clipped to at least this value, so that no point gets
    an (almost) infinite weight. With min_sigma=None, points with sigma <= 0 get NaN weight
    and are dropped by rasterise. NaN sigma gives NaN weight.
    """
    sigma = np.asarray(sigma, float)
    if mode is None:
        return np.ones_like(sigma)
    if min_sigma is not None:
        sigma = np.maximum(sigma, min_sigma)  # NaN stays NaN
    else:
        sigma = np.where(sigma > 0, sigma, np.nan)
    if mode == "std":
        return sigma
    if mode == "inv_std":
        return 1 / sigma
    if mode == "inv_var":
        return 1 / sigma**2
    raise ValueError(f"unknown weight mode: {mode}")


def fill_gaps(arr, max_gap_px):
    """Copy of arr with NaN pixels within max_gap_px of a valid pixel set to the nearest valid value."""
    arr = np.asarray(arr)
    empty = np.isnan(arr)
    if max_gap_px <= 0 or not empty.any() or empty.all():
        return arr.copy()
    dist, (iy, ix) = distance_transform_edt(empty, return_distances=True, return_indices=True)
    fill = empty & (dist <= max_gap_px)
    out = arr.copy()
    out[fill] = arr[iy[fill], ix[fill]]
    return out


def _sigma(df):
    s = df[GRAD_STD]
    return np.hypot(np.hypot(s["ux_std"], s["uy_std"]), np.hypot(s["vx_std"], s["vy_std"])).to_numpy()


def rasterise(df, variables, grid, x=X, y=Y, weight=None, fill_gap_px=0, min_sigma=MIN_SIGMA):
    """Weighted mean of each variable per pixel: sum(w * value) / sum(w).

    weight: None (plain mean), "std", "inv_std" or "inv_var"; w comes from the norm of the
            gradient std columns (ux_std, ...), so df needs them when weight is set
    min_sigma: noise floor of the gradient std for weighting (see observation_weights)
    fill_gap_px: fill empty pixels up to this distance with the nearest value
    Returns (means, counts): dicts variable -> (ny, nx) array; counts are before gap filling.
    """
    if isinstance(variables, str):
        variables = [variables]
    xo, yo = df[x].to_numpy(float), df[y].to_numpy(float)
    ix = np.floor((xo - grid.x_edges[0]) / grid.res)
    iy = np.floor((yo - grid.y_edges[0]) / grid.res)
    in_grid = np.isfinite(ix) & np.isfinite(iy) & (ix >= 0) & (ix < grid.nx) & (iy >= 0) & (iy < grid.ny)
    flat = np.where(in_grid, iy * grid.nx + ix, 0).astype(int)
    w = observation_weights(_sigma(df), weight, min_sigma) if weight else np.ones(len(df))
    n_pix = grid.nx * grid.ny
    means, counts = {}, {}
    for var in variables:
        v = df[var].to_numpy(float)
        ok = in_grid & np.isfinite(v) & np.isfinite(w) & (w > 0)
        sum_wv = np.bincount(flat[ok], weights=(w * v)[ok], minlength=n_pix)
        sum_w = np.bincount(flat[ok], weights=w[ok], minlength=n_pix)
        cnt = np.bincount(flat[ok], minlength=n_pix)
        avg = np.full(n_pix, np.nan)
        has = cnt > 0
        avg[has] = sum_wv[has] / sum_w[has]
        means[var] = fill_gaps(avg.reshape(grid.shape), fill_gap_px)
        counts[var] = cnt.reshape(grid.shape)
    return means, counts
