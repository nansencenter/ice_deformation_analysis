"""Maps and MP4 animations of values on trajectories: as points, or rasterised on a grid.

Frames are built with pysida.trajectories.subset_at_time (interpolation to the frame time,
or last point in a period) and pysida.point_raster.rasterise. Saving needs ffmpeg;
a progress bar is shown if tqdm is installed.
"""
import numpy as np

from pysida.deformation import GRAD_STD
from pysida.point_raster import MIN_SIGMA, make_grid, rasterise
from pysida.trajectories import TRAJ, TIME, X, Y, in_bbox, subset_at_time


def default_norm(values, kind="sequential", percentiles=(2, 98)):
    """Colour normalisation: percentile range for "sequential", +/- std for "diverging"."""
    from matplotlib.colors import Normalize
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if kind == "sequential":
        return Normalize(*np.percentile(v, percentiles))
    if kind == "diverging":
        s = np.std(v)
        return Normalize(-s, s)
    raise ValueError(f"unknown norm kind: {kind}")


def _cmap(cmap, bad="0.75"):
    import matplotlib
    cm = (matplotlib.colormaps[cmap] if isinstance(cmap, str) else cmap).copy()
    cm.set_bad(bad)
    return cm


def _setup_axes(ax, extent_km):
    ax.set_xlim(extent_km[0], extent_km[1])
    ax.set_ylim(extent_km[2], extent_km[3])
    ax.set_aspect("equal")
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")


def _save(anim, out_path, n_frames, fps, dpi, progress):
    from matplotlib import animation
    writer = animation.FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    callback, pbar = None, None
    if progress:
        try:
            from tqdm.auto import tqdm
            pbar = tqdm(total=n_frames, desc="frames", unit="frame")
            callback = lambda i, n: pbar.update(1)
        except ImportError:
            pass
    try:
        anim.save(out_path, writer=writer, dpi=dpi, progress_callback=callback)
    finally:
        if pbar is not None:
            pbar.close()


def _frame_label(t, method, window):
    if method == "last":
        return f"{t:%Y-%m-%d %H:%M} to {t + window:%Y-%m-%d %H:%M} UTC"
    return f"{t:%Y-%m-%d %H:%M} UTC"


def plot_raster(arr, grid, ax=None, cmap="plasma_r", norm=None, label=None, colorbar=True):
    """Show one raster (ny, nx) on `grid` with axes in km. Returns the AxesImage."""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 10))
    extent_km = [e / 1e3 for e in grid.extent]
    im = ax.imshow(arr, extent=extent_km, origin="lower", cmap=_cmap(cmap), norm=norm,
                   interpolation="nearest")
    _setup_axes(ax, extent_km)
    if colorbar:
        ax.figure.colorbar(im, ax=ax, label=label, shrink=0.3)
    return im


def animate_scatter(df, var, times, out_path, method="interp", window=None, x=X, y=Y,
                    traj=TRAJ, time=TIME, bbox=None, cmap="plasma_r", norm=None,
                    norm_kind="sequential", skip_nan=True, s=1, fps=10, dpi=150,
                    figsize=(10, 10), progress=True):
    """MP4 of `var` shown as points, one per trajectory, at each time in `times`.

    method, window: see pysida.trajectories.subset_at_time
    norm: matplotlib Normalize; default from default_norm(df[var], norm_kind)
    skip_nan: drop rows with NaN `var` before subsetting
    """
    import matplotlib.pyplot as plt
    from matplotlib import animation
    src = in_bbox(df.dropna(subset=[x, y]), x, y, bbox)
    norm = norm or default_norm(src[var], norm_kind)

    fig, ax = plt.subplots(figsize=figsize)
    _setup_axes(ax, [src[x].min() / 1e3, src[x].max() / 1e3, src[y].min() / 1e3, src[y].max() / 1e3])
    sc = ax.scatter([], [], c=[], cmap=_cmap(cmap), norm=norm, s=s)
    fig.colorbar(sc, ax=ax, label=var, shrink=0.3)
    title = ax.set_title("")

    def draw(i):
        pts = subset_at_time(src, times[i], var, method, window, x, y, traj, time, skip_nan=skip_nan)
        sc.set_offsets(pts[[x, y]].to_numpy() / 1e3)
        sc.set_array(pts[var].to_numpy())
        title.set_text(f"{_frame_label(times[i], method, window)}, {len(pts)} trajectories")
        return sc, title

    anim = animation.FuncAnimation(fig, draw, frames=len(times), interval=1000 / fps, blit=False)
    try:
        _save(anim, out_path, len(times), fps, dpi, progress)
    finally:
        plt.close(fig)
    return out_path


def animate_raster(df, var, times, out_path, grid=None, res=10_000, method="interp", window=None,
                   weight="inv_var", fill_gap_px=2, min_sigma=MIN_SIGMA, x=X, y=Y, traj=TRAJ,
                   time=TIME, bbox=None, cmap="plasma_r", norm=None, norm_kind="sequential",
                   skip_nan=False, fps=10, dpi=150, figsize=(10, 10), progress=True):
    """MP4 of `var` rasterised (pysida.point_raster.rasterise) at each time in `times`.

    grid: fixed Grid; default make_grid over df inside bbox with pixels of `res` m
    method, window, skip_nan: see pysida.trajectories.subset_at_time
    weight, fill_gap_px, min_sigma: see pysida.point_raster.rasterise
    """
    import matplotlib.pyplot as plt
    from matplotlib import animation
    if grid is None:
        grid = make_grid(df[x], df[y], res, bbox)
    norm = norm or default_norm(in_bbox(df, x, y, bbox)[var], norm_kind)
    variables = [var] + (GRAD_STD if weight else [])

    def frame(t):
        pts = subset_at_time(df, t, variables, method, window, x, y, traj, time, bbox, skip_nan)
        return rasterise(pts, var, grid, x, y, weight, fill_gap_px, min_sigma)[0][var]

    fig, ax = plt.subplots(figsize=figsize)
    im = plot_raster(np.full(grid.shape, np.nan), grid, ax=ax, cmap=cmap, norm=norm, label=var)
    title = ax.set_title("")

    def draw(i):
        im.set_data(frame(times[i]))
        title.set_text(f"{_frame_label(times[i], method, window)}, rasterised {var}")
        return im, title

    anim = animation.FuncAnimation(fig, draw, frames=len(times), interval=1000 / fps, blit=False)
    try:
        _save(anim, out_path, len(times), fps, dpi, progress)
    finally:
        plt.close(fig)
    return out_path
