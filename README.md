[![DOI](https://zenodo.org/badge/817801240.svg)](https://zenodo.org/doi/10.5281/zenodo.13301868)

# ice_deformation_analysis
Utilities to analyse sea ice deformation from RGPS, Sentinel, neXtSIM, etc

## Installation

```bash
pip install git+https://github.com/nansencenter/ice_deformation_analysis
```

or from a local clone:

```bash
pip install .        # regular install
pip install -e .     # editable install for development
pip install ".[nextsim]"  # with neXtSIM mesh support (pynextsim)
```

`cartopy` can be easier to install with conda: `conda install -c conda-forge cartopy`.

## Usage

The processing steps live in `pysida.scripts` and can be run as modules, e.g.:

```bash
python -m pysida.scripts.d_compute_deformation <pairs.npz>
```

## Trajectories and nodal strain

Strain can also be computed on the **nodes** of trajectories (LimoSat, neXtSIM virtual
drifters, RGPS, ...) instead of on triangular elements. For every pair of observation
times, the points seen at both times are triangulated; the velocity gradient of each
node is the area-weighted mean over its triangles, and their spread is kept as an
uncertainty (`ux_std`, ...).

```python
from pysida import trajectories as tr, nodal_strain as ns, point_raster as pr, animation as an

points = tr.from_limosat(df)            # or tr.from_nextsim_drifters(df), tr.from_rgps(df)
rates = ns.compute_strain_rates(points)  # div, shear, vort, total (1/day) on the row where a step ends
rates = ns.mask_bad_rates(rates)         # NaN where n_tri, dt, SNR or gradient std fail
strain = ns.windowed_strain(rates, window=1.0)   # window-mean strain_div, strain_shear, ... (1/day)

t = strain.time.min().ceil("D")
pts = tr.subset_at_time(strain, t, ns.STRAIN_VARS + ns.GRAD_STD)  # interpolated to t
grid = pr.make_grid(strain.x, strain.y, res=10_000)
means, counts = pr.rasterise(pts, ns.STRAIN_VARS, grid, weight="inv_var")

times = tr.frame_times(strain, pd.Timedelta(days=0.1))
an.animate_raster(strain, "strain_shear", times, "shear.mp4", grid=grid)
```

Modules: `pysida.deformation` (triangle quality, element and nodal gradients, invariants),
`pysida.trajectories` (standard layout `trajectory_id, time, x, y`, adapters, subsetting
in time), `pysida.nodal_strain`, `pysida.point_raster`, `pysida.animation`
(`pip install ".[anim]"` for progress bars; saving MP4 needs ffmpeg).

### Conventions (since 0.2.0)

- Rates are in 1/day everywhere, also in the element-based code (`Pair.get_speed` returns m/day).
- Deformation fields are named `div`, `shear`, `vort` (and `total`) instead of `e1`, `e2`, `e3`.
  `*_defor.npz` files saved by older versions are converted when loaded; `Defor.e1/e2/e3`
  still work, return values in the old units (1/s) and raise a `DeprecationWarning`.
- Triangle quality is set by `max_edge` (m) and `min_angle` (deg) instead of `r_min`
  (sqrt(area)/perimeter) and `a_max`. Approximately: `r_min` 0.12 -> 10 deg, 0.13 -> 12 deg,
  0.18 -> 20 deg; `a_max = k * res**2` -> `max_edge = sqrt(4k/sqrt(3)) * res` (200e6 m2 -> 21.5 km).
