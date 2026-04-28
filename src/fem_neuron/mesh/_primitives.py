"""Geometric primitives for the branched mesher.

Two flavors today, dispatched by ``config.mesh.primitive_shape``:

* ``cylinder_cone`` — gmsh ``addCylinder`` / ``addCone``. Smooth lateral
  surface but with periodic OCC parameterization, which makes gmsh trip
  on dense reconstructions ("Impossible to mesh periodic surface" — the
  M&S j7 unblocker).
* ``polygonal_prism`` — N-gon prism (uniform diameter) or N-gon frustum
  (tapered). All-flat lateral surface, non-periodic. ~1% surface-area
  error at N=12. Robust for the M&S-class morphologies that break
  ``cylinder_cone``.

Each primitive function returns the gmsh tag of the resulting 3D
solid. Callers feed those into the boolean-fuse stage that follows.
The two primitive flavors must be mutually-fusable since real cells
mix uniform and tapered segments — both flavors here build OCC volumes
(not meshes), so ``gmsh.model.occ.fuse`` works on them uniformly.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np


def add_segment_primitive(
    gmsh,
    p0: np.ndarray,
    p1: np.ndarray,
    d0: float,
    d1: float,
    *,
    primitive_shape: str,
    n_sides: int,
) -> int | None:
    """Add one section-segment primitive to gmsh's OCC kernel.

    Parameters
    ----------
    gmsh
        The imported ``gmsh`` module (caller manages init/clear).
    p0, p1
        Segment endpoints in µm, shape ``(3,)``.
    d0, d1
        Diameters in µm at ``p0`` and ``p1``.
    primitive_shape
        One of ``"cylinder_cone"``, ``"polygonal_prism"``,
        ``"swept_polygonal_prism"``. The swept variant is a future
        extension for smooth angle-handling along curving polylines;
        for now it falls back to ``polygonal_prism`` (no per-segment
        polygon-orientation continuity).
    n_sides
        Polygon side count for the polygonal flavors. Ignored for
        ``cylinder_cone``.

    Returns
    -------
    int | None
        The gmsh OCC tag of the new 3D volume, or ``None`` if the
        segment was zero-length (skipped).
    """
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    axis = p1 - p0
    L = float(np.linalg.norm(axis))
    if L < 1e-12:
        return None
    if primitive_shape == "cylinder_cone":
        return _add_cylinder_or_cone(gmsh, p0, axis, d0, d1)
    if primitive_shape in ("polygonal_prism", "swept_polygonal_prism"):
        # swept_polygonal_prism would tilt the polygon plane to the
        # averaged in/out tangent at each pt3d point; today it falls
        # through to per-segment perpendicular polygons (the simpler
        # case; gaps/overlaps at angled connections get absorbed by
        # the boolean fuse downstream).
        return _add_polygonal_prism(gmsh, p0, p1, d0, d1, n_sides)
    raise ValueError(
        f"Unknown primitive_shape={primitive_shape!r}; "
        "expected one of 'cylinder_cone', 'polygonal_prism', "
        "'swept_polygonal_prism'."
    )


def _add_cylinder_or_cone(
    gmsh, p0: np.ndarray, axis: np.ndarray, d0: float, d1: float
) -> int:
    """Cylinder if d0 == d1, otherwise cone (gmsh's tapered primitive).

    This preserves the old branched-mesher behavior — kept here so the
    config switch can route to it cleanly.
    """
    dx, dy, dz = float(axis[0]), float(axis[1]), float(axis[2])
    if abs(d0 - d1) < 1e-9:
        return gmsh.model.occ.addCylinder(
            float(p0[0]), float(p0[1]), float(p0[2]), dx, dy, dz, float(d0) / 2.0,
        )
    return gmsh.model.occ.addCone(
        float(p0[0]), float(p0[1]), float(p0[2]), dx, dy, dz,
        float(d0) / 2.0, float(d1) / 2.0,
    )


def _add_polygonal_prism(
    gmsh, p0: np.ndarray, p1: np.ndarray, d0: float, d1: float, n_sides: int
) -> int:
    """N-gon prism (uniform diameter) or N-gon frustum (tapered).

    Builds two parallel polygons (start and end), lofts a ruled solid
    between them. The polygon plane at each end is perpendicular to
    the local axis (p1 - p0); orientation around the axis is chosen so
    consecutive segments of the same section get a consistent reference
    direction (deterministic but not optimized for branch-point
    smoothness — that's the swept variant's job).

    With ``n_sides=12`` the lateral surface area underestimates the
    true cylinder by ~1%. Higher N reduces the error at the cost of
    more elements; lower N (≥6) is fine for visualization-grade runs.
    """
    if n_sides < 3:
        raise ValueError(f"n_sides={n_sides} too small; need ≥3.")
    axis = p1 - p0
    axis_hat = axis / np.linalg.norm(axis)

    # Local frame: pick e1 perpendicular to the axis (choose the world
    # axis least parallel to `axis` and Gram-Schmidt), e2 = axis × e1.
    # This is deterministic per segment but doesn't enforce continuity
    # across section pt3d points — `fuse` resolves any small overlap.
    ref = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(ref, axis_hat)) > 0.9:
        ref = np.array([0.0, 1.0, 0.0])
    e1 = ref - np.dot(ref, axis_hat) * axis_hat
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(axis_hat, e1)

    r0 = float(d0) / 2.0
    r1 = float(d1) / 2.0

    angles = np.linspace(0.0, 2.0 * np.pi, n_sides, endpoint=False)
    start_pts = []
    end_pts = []
    for theta in angles:
        offset = np.cos(theta) * e1 + np.sin(theta) * e2
        sp = p0 + r0 * offset
        ep = p1 + r1 * offset
        start_pts.append(gmsh.model.occ.addPoint(*[float(c) for c in sp]))
        end_pts.append(gmsh.model.occ.addPoint(*[float(c) for c in ep]))

    start_lines = [
        gmsh.model.occ.addLine(start_pts[i], start_pts[(i + 1) % n_sides])
        for i in range(n_sides)
    ]
    end_lines = [
        gmsh.model.occ.addLine(end_pts[i], end_pts[(i + 1) % n_sides])
        for i in range(n_sides)
    ]
    start_loop = gmsh.model.occ.addCurveLoop(start_lines)
    end_loop = gmsh.model.occ.addCurveLoop(end_lines)

    # ThruSections lofts a solid spanning the two closed wires. With
    # `makeRuled=True` the lateral faces are flat quads (one per side
    # of the polygon) — exactly what we want to avoid the periodic-
    # surface failure that round primitives hit on dense morphologies.
    out = gmsh.model.occ.addThruSections(
        [start_loop, end_loop], makeSolid=True, makeRuled=True,
    )
    vol_tags = [t for (dim, t) in out if dim == 3]
    if not vol_tags:
        raise RuntimeError(
            "addThruSections produced no 3D volume; "
            f"got {out!r} for prism segment p0={p0}, p1={p1}, n={n_sides}"
        )
    return vol_tags[0]
