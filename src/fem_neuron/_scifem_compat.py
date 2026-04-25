"""Minimal compatibility shim for `scifem.evaluate_function`.

The vendored CGx code (`src/fem_neuron/_vendor/cgx/`) imports `scifem` for
exactly one helper — point-evaluation of a `dolfinx.fem.Function` at a set
of points. Upstream `scifem` requires a fenics-basix nanobind-ABI version
that doesn't match our pinned env (Python 3.11 + dolfinx 0.9 + basix 0.2.8).
Rather than fight conda metadata, we vendor the one helper we need and
patch CGx to import from this module. See PROJECT_PLAN.md for context.

If we later move to an env where upstream `scifem` installs cleanly, we can
drop this shim and revert the CGx patches.
"""

from __future__ import annotations

import numpy as np
import dolfinx.fem  # noqa: F401  (some dolfinx subpackages need eager import)
from dolfinx import geometry as _geom


def evaluate_function(function, points):
    """Evaluate a `dolfinx.fem.Function` at a set of points.

    Mirrors the surface of `scifem.evaluate_function(function, points)` that
    CGx actually uses. For each point, find a containing cell via the mesh
    bounding-box tree, then call `function.eval`.

    Parameters
    ----------
    function : dolfinx.fem.Function
    points : array-like, shape (N, 3) — also accepts (3, N) for convenience.

    Returns
    -------
    np.ndarray, shape (N, value_size). Points outside the mesh return zeros
    (matching scifem's "no owner" convention).
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[None, :]
    if pts.ndim == 2 and pts.shape[0] == 3 and pts.shape[1] != 3:
        pts = pts.T
    if pts.shape[1] != 3:
        raise ValueError(f"points must be shape (N,3); got {pts.shape}")

    mesh = function.function_space.mesh
    tree = _geom.bb_tree(mesh, mesh.topology.dim)
    candidates = _geom.compute_collisions_points(tree, pts)
    colliding = _geom.compute_colliding_cells(mesh, candidates, pts)

    # `compute_colliding_cells` returns an AdjacencyList; pull first cell per point.
    offsets = colliding.offsets
    array = colliding.array
    n = pts.shape[0]
    point_cells = np.full(n, -1, dtype=np.int32)
    for i in range(n):
        if offsets[i + 1] > offsets[i]:
            point_cells[i] = int(array[offsets[i]])

    valid = point_cells >= 0
    bs = function.function_space.dofmap.bs
    out = np.zeros((n, bs), dtype=np.float64)
    if valid.any():
        out[valid] = function.eval(pts[valid], point_cells[valid])
    return out
