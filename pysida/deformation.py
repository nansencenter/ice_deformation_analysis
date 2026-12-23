"""Velocity gradients and deformation invariants on triangles and on nodes.

Shared core of the element-based (pysida.lib) and node-based (pysida.nodal_strain) code.

Conventions
-----------
- x, y in metres, time in days, velocities in m/day, rates in 1/day.
- Velocity gradient components: ux = du/dx, uy = du/dy, vx = dv/dx, vy = dv/dy.
- Invariants: div = ux + vy, shear = sqrt((ux - vy)^2 + (uy + vx)^2),
  vort = vx - uy, total = sqrt(div^2 + shear^2).
- Triangle quality: longest edge <= max_edge (m) and smallest angle >= min_angle (deg).
  For reference, the former sqrt(area)/perimeter limits map approximately to
  r_min=0.12 -> 10 deg, 0.13 -> 12 deg, 0.18 -> 20 deg, and the former area limits
  to a_max=200e6 m2 -> 21.5 km, a_max=k*res**2 -> sqrt(4k/sqrt(3))*res (equilateral).
"""
import numpy as np
from scipy.spatial import Delaunay, QhullError

DAY_SECONDS = 24 * 60 * 60

# Names of the four velocity-gradient components and of their standard deviations
GRAD = ["ux", "uy", "vx", "vy"]
GRAD_STD = [g + "_std" for g in GRAD]

# Default triangle quality limits
MAX_EDGE = 20e3
MIN_ANGLE = 10.0


def invariants(ux, uy, vx, vy):
    """Divergence, maximum shear, vorticity and total deformation.

    Works on rates (1/day) and on accumulated strain alike.
    """
    ux, uy, vx, vy = (np.asarray(v) for v in (ux, uy, vx, vy))
    div = ux + vy
    shear = np.hypot(ux - vy, uy + vx)
    vort = vx - uy
    return div, shear, vort, np.hypot(div, shear)


def triangle_geometry(x, y, tri):
    """Geometry of triangles `tri` (m, 3) on nodes (x, y).

    Returns
    -------
    det : (m,) twice the signed area (positive for counter-clockwise corners)
    edges : (m, 3) edge lengths sorted from shortest to longest
    sin_min : (m,) sine of the smallest angle
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    # subtract the mean to reduce rounding error with large coordinates
    xy = np.column_stack([x - x.mean(), y - y.mean()]) if len(x) else np.zeros((0, 2))
    p = xy[tri]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    edges = np.sort(np.stack([np.hypot(*e1.T), np.hypot(*e2.T), np.hypot(*(e2 - e1).T)], 1), axis=1)
    # the smallest angle lies between the two longest edges: sin = 2 * area / (product of the edges)
    sin_min = np.abs(det) / np.maximum(edges[:, 1] * edges[:, 2], 1e-30)
    return det, edges, sin_min


def good_triangles(x, y, tri, max_edge=MAX_EDGE, min_angle=MIN_ANGLE):
    """Boolean mask of triangles with longest edge <= max_edge (m) and smallest angle >= min_angle (deg).

    None disables a criterion.
    """
    _, edges, sin_min = triangle_geometry(x, y, tri)
    ok = np.ones(len(edges), bool)
    if max_edge is not None:
        ok &= edges[:, 2] <= max_edge
    if min_angle is not None:
        ok &= sin_min >= np.sin(np.radians(min_angle))
    return ok


def element_gradients(x, y, u, v, tri):
    """Velocity gradients (ux, uy, vx, vy) on each triangle, assuming linear velocity inside it.

    Units: velocity units / coordinate units (m/day / m = 1/day). Degenerate triangles give inf/NaN.
    """
    x, y, u, v = (np.asarray(a, float) for a in (x, y, u, v))
    det, _, _ = triangle_geometry(x, y, tri)
    dx1, dx2 = x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]]
    dy1, dy2 = y[tri[:, 1]] - y[tri[:, 0]], y[tri[:, 2]] - y[tri[:, 0]]
    vel = np.column_stack([u, v])
    d1, d2 = vel[tri[:, 1]] - vel[tri[:, 0]], vel[tri[:, 2]] - vel[tri[:, 0]]
    with np.errstate(divide="ignore", invalid="ignore"):
        # Cramer's rule for [d1; d2] = [e1; e2] @ [d/dx; d/dy]
        ddx = (d1 * dy2[:, None] - d2 * dy1[:, None]) / det[:, None]  # ux, vx
        ddy = (d2 * dx1[:, None] - d1 * dx2[:, None]) / det[:, None]  # uy, vy
    return ddx[:, 0], ddy[:, 0], ddx[:, 1], ddy[:, 1]


def isolated_points(x0, y0, x1, y1, max_misfit, max_edge=MAX_EDGE, min_ratio=2.0):
    """Points that do not move with their neighbours, most likely wrong matches: boolean mask (n,).

    The misfit of a point is the second smallest difference between its displacement and those of its
    neighbours: the point moves differently from all of them but one. Points beside a crack have a small
    misfit, because they still move with the neighbours on their own side. A point is marked if its misfit
    exceeds max_misfit (m) and also min_ratio times the scatter among the neighbours themselves (median
    distance from their median displacement), which spares real motion in strongly deforming ice.

    Neighbours are connected by a Delaunay edge of at most max_edge (m) at the first time; points with
    fewer than 3 neighbours are not tested. x0, y0: positions at the first time; x1, y1: the same points
    at the second time (m).
    """
    x0, y0, x1, y1 = (np.asarray(a, float) for a in (x0, y0, x1, y1))
    n = len(x0)
    mask = np.zeros(n, bool)
    if n < 4:
        return mask
    try:
        start, j = Delaunay(np.column_stack([x0 - x0.mean(), y0 - y0.mean()])).vertex_neighbor_vertices
    except QhullError:  # e.g. collinear points
        return mask
    i = np.repeat(np.arange(n), np.diff(start))  # the neighbours of point i are j
    near = np.hypot(x0[i] - x0[j], y0[i] - y0[j]) <= max_edge
    i, j = i[near], j[near]
    count = np.bincount(i, minlength=n)
    first = np.cumsum(count) - count
    u, v = x1 - x0, y1 - y0
    alike = np.bincount(i, np.hypot(u[i] - u[j], v[i] - v[j]) <= max_misfit, n)  # neighbours that move alike
    for k in np.flatnonzero((count >= 3) & (alike <= 1)):
        un, vn = u[j[first[k]:first[k] + count[k]]], v[j[first[k]:first[k] + count[k]]]
        misfit = np.sort(np.hypot(un - u[k], vn - v[k]))[1]
        scatter = np.median(np.hypot(un - np.median(un), vn - np.median(vn)))
        mask[k] = misfit > min_ratio * scatter
    return mask


def nodal_gradients(x0, y0, x1, y1, dt, max_edge=MAX_EDGE, min_angle=MIN_ANGLE):
    """Area-weighted nodal velocity gradients for one pair of observations of the same nodes.

    x0, y0: node positions at the first time; x1, y1: the same nodes at the second time (m);
    dt: time between them (days). The nodes are triangulated (Delaunay) at the first time,
    triangles failing `good_triangles` are dropped, and the gradient of each node is the
    area-weighted mean over the triangles around it.

    Returns
    -------
    grad : (n, 4) ux, uy, vx, vy (1/day), NaN for nodes without a valid triangle
    count : (n,) number of valid triangles around each node
    std : (n, 4) area-weighted standard deviation of the gradients over those triangles
          (0 for nodes with a single triangle)
    """
    n = len(x0)
    out, sd, count = np.full((n, 4), np.nan), np.full((n, 4), np.nan), np.zeros(n, int)
    if n < 3:
        return out, count, sd
    x0, y0 = np.asarray(x0, float), np.asarray(y0, float)
    try:
        tri = Delaunay(np.column_stack([x0 - x0.mean(), y0 - y0.mean()])).simplices
    except QhullError:  # e.g. collinear points
        return out, count, sd
    tri = tri[good_triangles(x0, y0, tri, max_edge, min_angle)]
    if len(tri) == 0:
        return out, count, sd

    u = (np.asarray(x1, float) - x0) / dt
    v = (np.asarray(y1, float) - y0) / dt
    grad = np.column_stack(element_gradients(x0, y0, u, v, tri))
    det, _, _ = triangle_geometry(x0, y0, tri)

    area, nodes = np.abs(det) / 2, tri.ravel()
    area3 = np.repeat(area, 3)
    wsum = np.bincount(nodes, area3, n)
    count = np.bincount(nodes, minlength=n)
    has = count > 0
    for k in range(4):
        s = np.bincount(nodes, area3 * np.repeat(grad[:, k], 3), n)
        out[has, k] = s[has] / wsum[has]
        dev2 = (np.repeat(grad[:, k], 3) - out[nodes, k]) ** 2
        sd[has, k] = np.sqrt(np.bincount(nodes, area3 * dev2, n)[has] / wsum[has])
    return out, count, sd
