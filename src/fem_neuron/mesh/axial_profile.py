"""Put a straightened section's resistance and membrane where they were traced.

``mesh.simplify_pt3d_polyline`` meshes a section as one straight taper with
the traced shape's total resistance. Real sections pinch and swell, so the
resistance sits elsewhere along them. Instead of meshing the pinches, scale
the intracellular conductivity along the taper, and likewise the membrane.
"""
from __future__ import annotations

import numpy as np

_LIMITS = (1e-3, 1e3)


def _cumulative_resistance(points: np.ndarray, diams: np.ndarray, u: np.ndarray):
    """∫ds/d² from the start to each arc-length fraction in ``u``."""
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    x = u * s[-1]
    knots = np.unique(np.r_[s, x])
    keep = np.r_[True, np.diff(s) > 0]          # repeated points
    d = np.interp(knots, s[keep], diams[keep])
    r = np.r_[0.0, np.cumsum(np.diff(knots) / (d[:-1] * d[1:]))]   # exact for a cone
    return np.interp(x, knots, r)


def conductivity_profile(traced_pts, traced_d, meshed_pts, meshed_d, bin_um: float = 0.1):
    """(edges, factor): conductivity factor in each bin of the meshed path,
    by arc-length fraction, that gives it the traced path's resistance.

    Bins are finer than the mesh; ``cell_factors`` averages over elements.
    """
    traced_pts, meshed_pts = np.asarray(traced_pts, float), np.asarray(meshed_pts, float)
    length = np.linalg.norm(np.diff(meshed_pts, axis=0), axis=1).sum()
    edges = np.linspace(0.0, 1.0, max(1, int(round(length / bin_um))) + 1)
    r_mesh = np.diff(_cumulative_resistance(meshed_pts, np.asarray(meshed_d, float), edges))
    r_true = np.diff(_cumulative_resistance(traced_pts, np.asarray(traced_d, float), edges))
    return edges, r_mesh / r_true


def _cumulative_lateral(points: np.ndarray, diams: np.ndarray, u: np.ndarray):
    """∫d ds (lateral area / π) from the start to each arc-length fraction."""
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    x = u * s[-1]
    knots = np.unique(np.r_[s, x])
    keep = np.r_[True, np.diff(s) > 0]
    d = np.interp(knots, s[keep], diams[keep])
    a = np.r_[0.0, np.cumsum(np.diff(knots) * (d[:-1] + d[1:]) / 2)]
    return np.interp(x, knots, a)


def membrane_profile(traced_pts, traced_d, meshed_pts, meshed_d, bin_um: float = 0.1):
    """(edges, meshed/traced membrane in each bin).

    The inverse of the membrane factor, so that ``1 / cell_factors(...)`` is
    the factor averaged over each element.
    """
    traced_pts, meshed_pts = np.asarray(traced_pts, float), np.asarray(meshed_pts, float)
    length = np.linalg.norm(np.diff(meshed_pts, axis=0), axis=1).sum()
    edges = np.linspace(0.0, 1.0, max(1, int(round(length / bin_um))) + 1)
    a_mesh = np.diff(_cumulative_lateral(meshed_pts, np.asarray(meshed_d, float), edges))
    a_true = np.diff(_cumulative_lateral(traced_pts, np.asarray(traced_d, float), edges))
    return edges, a_mesh / a_true


def cell_factors(vertices_um: np.ndarray, paths, profiles, root: int = 0) -> np.ndarray:
    """Conductivity factor of each element inside the cell.

    ``vertices_um`` is (elements, vertices, 3). An element gets the average
    resistance over the stretch of path it spans: sampling the profile at
    midpoints instead lets current leak past a short pinch through elements
    straddling its edge, by an amount that depends on the mesh. An element
    belongs to the path its midpoint is deepest inside of; the soma (``root``)
    wins where a process is buried in it. ``profiles[i]`` is None (factor 1)
    or ``conductivity_profile``'s result.
    """
    verts = np.asarray(vertices_um, float)
    x = verts.mean(axis=1)
    best, factor = np.full(len(x), np.inf), np.ones(len(x))
    order = [root] + [i for i in range(len(paths)) if i != root]
    in_root = np.zeros(len(x), dtype=bool)
    for i in order:
        p, d = np.asarray(paths[i].points_um, float), np.asarray(paths[i].diameters_um, float)
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        s = np.r_[0.0, np.cumsum(seg)]
        for k in np.flatnonzero(seg > 0):
            axis = (p[k + 1] - p[k]) / seg[k]
            rel = x - p[k]
            along = rel @ axis
            t = np.clip(along, 0.0, seg[k])
            radius = 0.5 * np.interp(t, [0.0, seg[k]], [d[k], d[k + 1]])
            depth = np.linalg.norm(rel - t[:, None] * axis, axis=1) / radius
            better = (depth < best) & ~in_root
            best[better] = depth[better]
            if profiles[i] is None:
                factor[better] = 1.0
            else:
                edges, f = profiles[i]
                ends = (verts[better] - p[k]) @ axis
                lo = np.clip((s[k] + ends.min(axis=1)) / s[-1], 0.0, 1.0)
                hi = np.clip((s[k] + ends.max(axis=1)) / s[-1], 0.0, 1.0)
                # wholly past an end of the path: use the end's own value
                lo, hi = np.minimum(lo, 1.0 - 1e-6), np.maximum(hi, 1e-6)
                hi = np.maximum(hi, lo + 1e-6)
                cum = np.r_[0.0, np.cumsum(np.diff(edges) / f)]
                factor[better] = np.clip(
                    (hi - lo) / (np.interp(hi, edges, cum) - np.interp(lo, edges, cum)), *_LIMITS)
        if i == root:
            in_root = best <= 1.0
    return factor
