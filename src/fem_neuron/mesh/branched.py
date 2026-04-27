"""Graded gmsh mesh: a branched cell ICS (multiple connected cylinders)
embedded in an outer box, with cell size graded by distance from the
membrane surface.

For M4 stage 3a we assume all sections share a single diameter — branches
form a Y or T junction with cylinders of equal radius. Variable-diameter
support (M4 stage 3b) and arbitrary SWC trees (M4 stage 3c) follow.

Geometry-build strategy:
  1. For each section, build a chain of `gmsh.addCylinder(p_i, p_{i+1}, r)`
     calls along the section's pt3d polyline.
  2. Boolean-fuse all the section cylinders into a single solid (the cell
     ICS). gmsh OCC's `fuse` removes internal cap interfaces, leaving a
     clean Y- or branched-tube solid.
  3. Add the outer box.
  4. Boolean-fragment box ∪ ICS to get separate ICS and ECS volumes that
     share the membrane interface.
  5. Tag with cgx convention (1=ICS, 2=ECS, 3=outer, 4=membrane).
  6. Distance+threshold size field over the membrane surface.

Output: cgx-compatible XDMF (mesh + cell tags + facet tags).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import tempfile

import numpy as np
from mpi4py import MPI

import dolfinx
import gmsh

from fem_neuron.mesh.cylinder import (
    TAG_ICS, TAG_ECS, TAG_OUTER, TAG_MEMBRANE,
)


@dataclass(frozen=True)
class SectionPath:
    """A single section's geometry: a polyline of (x, y, z) points (in µm)
    plus a single diameter (µm).

    For M4 stage 3a all sections must share the same diameter (the mesher
    assumes uniform cylinders). Variable-radius support comes later.
    """
    points_um: np.ndarray            # shape (n, 3) — pt3d coordinates in µm
    diameter_um: float

    def __post_init__(self):
        if self.points_um.shape[0] < 2:
            raise ValueError("SectionPath needs at least 2 points (start, end).")
        if self.diameter_um <= 0:
            raise ValueError("SectionPath diameter must be positive.")


@dataclass(frozen=True)
class BranchedMeshSpec:
    """Spec for a branched cell ICS in a graded outer box."""

    sections: list                     # list[SectionPath]
    ecs_pad_um: float                  # box pad beyond cell bounding box
    h_membrane_um: float = 1.0
    h_outer_um: float = 80.0
    grade_distance_um: float | None = None
    # Tet-quality post-processing: gmsh's Netgen optimizer typically
    # repositions interior vertices to improve worst-element quality.
    # Off by default for backwards-compat; on noticeably improves the
    # FEM-vs-NEURON match in our M4 diagnostic.
    optimize_netgen: bool = False

    @property
    def cell_bbox_um(self) -> tuple[np.ndarray, np.ndarray]:
        """Min/max (x,y,z) of all section pt3d points combined, in µm.

        Used to size the outer box. The actual cylinders extend a bit
        beyond their endpoint points (radius worth in any direction at
        the caps), so we pad by max diameter when sizing the box.
        """
        all_pts = np.vstack([s.points_um for s in self.sections])
        return all_pts.min(axis=0), all_pts.max(axis=0)


def cylinder_branched_to_xdmf(spec: BranchedMeshSpec, out_stem: Path) -> Path:
    """Build a graded gmsh mesh of a branched cell + outer ECS box.

    Returns the cell-tags XDMF path (same file holds facet tags too).
    """
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    mesh_path = out_stem.with_suffix(".xdmf")
    facets_path = out_stem.parent / f"{out_stem.name}_facets.xdmf"
    # MPI-safe shared path for the intermediate .msh: deterministic
    # (all ranks know it) rather than a per-rank tempdir.
    msh_path = out_stem.parent / f"{out_stem.name}.msh"

    # Outer box: bound the cell + pad
    cell_min, cell_max = spec.cell_bbox_um
    max_diam = max(s.diameter_um for s in spec.sections)
    pad = spec.ecs_pad_um
    box_min = cell_min - pad - max_diam / 2
    box_max = cell_max + pad + max_diam / 2
    grade_d = spec.grade_distance_um if spec.grade_distance_um is not None else pad

    # MPI: gmsh build on rank 0 only (serial), then COLLECTIVE
    # read_from_msh + XDMF write on all ranks (the env's HDF5 is
    # MPI-built; dolfinx XDMF works in parallel as long as all ranks
    # use the same shared path — which we get by writing msh_path /
    # mesh_path / facets_path next to a deterministic out_stem rather
    # than per-rank tempdirs).
    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        _build_branched_mesh_rank0(spec, box_min, box_max, grade_d, msh_path)
    comm.Barrier()
    mesh, ct, ft = dolfinx.io.gmshio.read_from_msh(
        str(msh_path), MPI.COMM_WORLD, gdim=3,
    )
    ct.name = "ct"
    ft.name = "ft"
    with dolfinx.io.XDMFFile(MPI.COMM_WORLD, mesh_path, "w") as f:
        f.write_mesh(mesh)
        f.write_meshtags(ct, mesh.geometry)
        f.write_meshtags(ft, mesh.geometry)
    with dolfinx.io.XDMFFile(MPI.COMM_WORLD, facets_path, "w") as f:
        f.write_mesh(mesh)
        f.write_meshtags(ft, mesh.geometry)
    if comm.rank == 0:
        try:
            msh_path.unlink()
        except FileNotFoundError:
            pass

    n_local = mesh.topology.index_map(mesh.topology.dim).size_local
    n_global = mesh.topology.index_map(mesh.topology.dim).size_global
    if comm.rank == 0:
        print(
            f"[branched mesh] {len(spec.sections)} sections, "
            f"pad={pad}µm; h={spec.h_membrane_um}→{spec.h_outer_um}µm "
            f"over {grade_d}µm; cells={n_global} (local on rank 0: {n_local})"
        )
    return mesh_path


def _build_branched_mesh_rank0(spec, box_min, box_max, grade_d, msh_path):
    """Build the gmsh model + write the .msh file. Rank 0 only.

    Factored out so the rank-0 guard at the call site stays a thin
    `if rank == 0:` wrapper rather than a deeply-indented block.
    """
    pad = spec.ecs_pad_um
    # gmsh state can get into a wedged state across multiple calls in
    # the same process. Use isInitialized + clear.
    try:
        already = bool(gmsh.isInitialized())
    except Exception:
        already = False
    if not already:
        gmsh.initialize()
    gmsh.clear()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    try:
        gmsh.model.add("branched_cell")

        # Build cylinders for each section's polyline
        cyl_tags: list[int] = []
        for sec_path in spec.sections:
            r = sec_path.diameter_um / 2.0
            pts = sec_path.points_um
            for i in range(pts.shape[0] - 1):
                p0, p1 = pts[i], pts[i + 1]
                dx, dy, dz = p1 - p0
                if dx == 0 and dy == 0 and dz == 0:
                    continue   # zero-length segment, skip
                tag = gmsh.model.occ.addCylinder(
                    float(p0[0]), float(p0[1]), float(p0[2]),
                    float(dx), float(dy), float(dz),
                    r,
                )
                cyl_tags.append(tag)

        if not cyl_tags:
            raise ValueError("No cylinders generated — every section had zero length?")

        # Fuse into a single ICS solid (removes internal cap interfaces).
        if len(cyl_tags) == 1:
            ics_tag = cyl_tags[0]
        else:
            fused, _map = gmsh.model.occ.fuse(
                [(3, cyl_tags[0])],
                [(3, t) for t in cyl_tags[1:]],
            )
            assert len(fused) == 1, f"Expected single fused solid, got {fused}"
            ics_tag = fused[0][1]

        # Outer box
        Bx_lo, By_lo, Bz_lo = box_min
        Bx_hi, By_hi, Bz_hi = box_max
        box_tag = gmsh.model.occ.addBox(
            float(Bx_lo), float(By_lo), float(Bz_lo),
            float(Bx_hi - Bx_lo), float(By_hi - By_lo), float(Bz_hi - Bz_lo),
        )

        # Fragment to get ICS + ECS as separate volumes sharing the
        # membrane surface as a shared interface.
        frags, _ = gmsh.model.occ.fragment([(3, box_tag)], [(3, ics_tag)])
        gmsh.model.occ.synchronize()

        # Identify ICS (smaller volume) vs ECS (larger volume)
        vol_ics = vol_ecs = None
        masses = {}
        for dim, tag in frags:
            if dim != 3:
                continue
            masses[tag] = gmsh.model.occ.getMass(3, tag)
        sorted_tags = sorted(masses, key=masses.get)
        vol_ics = sorted_tags[0]
        vol_ecs = sorted_tags[-1]
        if vol_ics == vol_ecs:
            raise RuntimeError(f"Failed to identify ICS/ECS among volumes {masses}")

        # Surfaces shared between ICS and ECS = membrane.
        # Surfaces only on ECS (not on ICS) = outer wall.
        ics_surfs = set(s for _, s in gmsh.model.getBoundary([(3, vol_ics)], oriented=False))
        ecs_surfs = set(s for _, s in gmsh.model.getBoundary([(3, vol_ecs)], oriented=False))
        mem_surfs = sorted(ics_surfs & ecs_surfs)
        outer_surfs = sorted(ecs_surfs - ics_surfs)

        gmsh.model.addPhysicalGroup(3, [vol_ics], TAG_ICS)
        gmsh.model.addPhysicalGroup(3, [vol_ecs], TAG_ECS)
        gmsh.model.addPhysicalGroup(2, mem_surfs, TAG_MEMBRANE)
        gmsh.model.addPhysicalGroup(2, outer_surfs, TAG_OUTER)

        # Size field: graded by distance from membrane surfaces
        f_dist = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(f_dist, "SurfacesList", mem_surfs)
        f_th = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(f_th, "InField", f_dist)
        gmsh.model.mesh.field.setNumber(f_th, "SizeMin", spec.h_membrane_um)
        gmsh.model.mesh.field.setNumber(f_th, "SizeMax", spec.h_outer_um)
        gmsh.model.mesh.field.setNumber(f_th, "DistMin", 0.0)
        gmsh.model.mesh.field.setNumber(f_th, "DistMax", grade_d)
        gmsh.model.mesh.field.setNumber(f_th, "StopAtDistMax", 1)
        gmsh.model.mesh.field.setAsBackgroundMesh(f_th)

        gmsh.model.mesh.generate(3)
        if spec.optimize_netgen:
            gmsh.model.mesh.optimize("Netgen")

        gmsh.write(str(msh_path))
        print(
            f"[branched mesh rank0] {len(spec.sections)} sections, "
            f"{len(cyl_tags)} cylinders, pad={pad}µm; "
            f"h={spec.h_membrane_um}→{spec.h_outer_um}µm over {grade_d}µm; "
            f".msh written to {msh_path}"
        )
    finally:
        # Don't gmsh.finalize(); gmsh.clear() at the next call resets
        # state without the re-init flakiness we saw before.
        pass
