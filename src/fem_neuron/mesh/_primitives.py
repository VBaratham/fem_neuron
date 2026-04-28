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

    Two paths:

    * **Uniform** (d0 == d1): build a planar N-gon surface at p0
      perpendicular to the segment axis, then ``gmsh.occ.extrude`` it
      by (p1 - p0). Cheap — extrude is O(N) OCC operations.
    * **Tapered** (d0 != d1): build start + end polygons and use
      ``gmsh.occ.addThruSections([start_loop, end_loop],
      makeSolid=True, makeRuled=True)``. Heavier (loft solver) but
      needed for diameter changes.

    The uniform path is essential for performance on real cells: a
    typical M&S morphology has a few tapered hillock segments and
    hundreds of uniform-diameter segments. Routing every segment
    through ThruSections would dominate the build time.

    With ``n_sides=12`` the lateral surface area underestimates the
    true cylinder by ~1%. Higher N reduces error; lower N (≥6) is
    fine for visualization-grade runs.
    """
    if n_sides < 3:
        raise ValueError(f"n_sides={n_sides} too small; need ≥3.")
    axis = p1 - p0
    axis_hat = axis / np.linalg.norm(axis)

    # Local frame: pick e1 perpendicular to axis (choose the world
    # axis least parallel and Gram-Schmidt), e2 = axis × e1.
    ref = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(ref, axis_hat)) > 0.9:
        ref = np.array([0.0, 1.0, 0.0])
    e1 = ref - np.dot(ref, axis_hat) * axis_hat
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(axis_hat, e1)

    r0 = float(d0) / 2.0
    r1 = float(d1) / 2.0
    angles = np.linspace(0.0, 2.0 * np.pi, n_sides, endpoint=False)

    if abs(r0 - r1) < 1e-9:
        return _polygonal_prism_uniform(
            gmsh, p0, axis, r0, n_sides, angles, e1, e2,
        )
    return _polygonal_prism_tapered(
        gmsh, p0, p1, r0, r1, n_sides, angles, e1, e2,
    )


def _polygonal_prism_uniform(
    gmsh, p0: np.ndarray, axis: np.ndarray, r: float, n_sides: int,
    angles: np.ndarray, e1: np.ndarray, e2: np.ndarray,
) -> int:
    """Uniform-diameter prism via planar polygon + ``occ.extrude``.

    Much faster than ThruSections — important on real cell
    reconstructions which have hundreds of segments.
    """
    pt_tags = []
    for theta in angles:
        offset = np.cos(theta) * e1 + np.sin(theta) * e2
        pt = p0 + r * offset
        pt_tags.append(gmsh.model.occ.addPoint(*[float(c) for c in pt]))
    line_tags = [
        gmsh.model.occ.addLine(pt_tags[i], pt_tags[(i + 1) % n_sides])
        for i in range(n_sides)
    ]
    loop = gmsh.model.occ.addCurveLoop(line_tags)
    surface = gmsh.model.occ.addPlaneSurface([loop])

    out = gmsh.model.occ.extrude(
        [(2, surface)],
        float(axis[0]), float(axis[1]), float(axis[2]),
    )
    # extrude returns a list of (dim, tag) pairs in this order: the
    # extruded surface (dim=2), the resulting volume (dim=3), and one
    # (dim=2) entry per lateral face (N of them). The (3, tag) is the
    # one we want.
    vol_tags = [t for (dim, t) in out if dim == 3]
    if not vol_tags:
        raise RuntimeError(f"extrude produced no 3D volume: {out!r}")
    return vol_tags[0]


def _polygonal_prism_tapered(
    gmsh, p0: np.ndarray, p1: np.ndarray, r0: float, r1: float,
    n_sides: int, angles: np.ndarray, e1: np.ndarray, e2: np.ndarray,
) -> int:
    """Tapered prism via two polygons + addThruSections (heavy)."""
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
    out = gmsh.model.occ.addThruSections(
        [start_loop, end_loop], makeSolid=True, makeRuled=True,
    )
    vol_tags = [t for (dim, t) in out if dim == 3]
    if not vol_tags:
        raise RuntimeError(
            f"addThruSections produced no 3D volume: {out!r}"
        )
    return vol_tags[0]
