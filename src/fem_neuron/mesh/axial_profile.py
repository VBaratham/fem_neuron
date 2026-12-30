"""Put a straightened section's axial resistance where it was traced.

``mesh.simplify_pt3d_polyline`` meshes a section as one straight taper with
the traced shape's total resistance. Real sections pinch and swell, so the
resistance sits elsewhere along them. Instead of meshing the pinches, scale
the intracellular conductivity along the taper.
"""
from __future__ import annotations

import numpy as np

_LIMITS = (0.01, 100.0)


def _cumulative_resistance(points: np.ndarray, diams: np.ndarray, u: np.ndarray):
    """∫ds/d² from the start to each arc-length fraction in ``u``."""
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    x = u * s[-1]
    knots = np.unique(np.r_[s, x])
    keep = np.r_[True, np.diff(s) > 0]          # repeated points
    d = np.interp(knots, s[keep], diams[keep])
    r = np.r_[0.0, np.cumsum(np.diff(knots) / (d[:-1] * d[1:]))]   # exact for a cone
    return np.interp(x, knots, r)


def conductivity_profile(traced_pts, traced_d, meshed_pts, meshed_d, bin_um: float = 6.0):
    """(edges, factor): conductivity factor in each bin of the meshed path,
    by arc-length fraction, that gives it the traced path's resistance.

    Bins need to span several mesh elements: current leaks past a short,
    very resistive stretch through elements that straddle its edge. Past a
    4 µm pinch to 0.07 µm, with 1 µm elements, V_m was 13-15% too high with
    1.5 µm bins and within 2% with 6 µm ones.
    """
    traced_pts, meshed_pts = np.asarray(traced_pts, float), np.asarray(meshed_pts, float)
    length = np.linalg.norm(np.diff(meshed_pts, axis=0), axis=1).sum()
    edges = np.linspace(0.0, 1.0, max(1, int(round(length / bin_um))) + 1)
    r_mesh = np.diff(_cumulative_resistance(meshed_pts, np.asarray(meshed_d, float), edges))
    r_true = np.diff(_cumulative_resistance(traced_pts, np.asarray(traced_d, float), edges))
    return edges, np.clip(r_mesh / r_true, *_LIMITS)


def cell_factors(midpoints_um: np.ndarray, paths, profiles, root: int = 0) -> np.ndarray:
    """Conductivity factor at each point inside the cell.

    A point belongs to the path it is deepest inside of; the soma (``root``)
    wins where a process is buried in it. ``profiles[i]`` is None (factor 1)
    or ``conductivity_profile``'s result.
    """
    x = np.asarray(midpoints_um, float)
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
                u = (s[k] + t[better]) / s[-1]
                factor[better] = f[np.clip(np.searchsorted(edges, u, side="right") - 1, 0, len(f) - 1)]
        if i == root:
            in_root = best <= 1.0
    return factor
