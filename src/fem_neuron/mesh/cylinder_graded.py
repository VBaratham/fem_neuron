"""Graded gmsh mesh: cylindrical ICS embedded in an outer box, with cell
size that grows with distance from the cable.

Unlike the structured-uniform `cylinder_to_xdmf` mesher, this one:
  - Builds geometry through gmsh (OCC kernel) so the cylinder is a true
    cylindrical surface, not staircase-rasterized.
  - Uses a gmsh size field — small cells (~`h_membrane_um`) near the
    membrane, growing linearly with distance to ~`h_outer_um` at the
    outer wall — so we can use mm-scale boxes without exploding DOF
    count.
  - Outputs the same cgx-compatible XDMF pair (cell tags 1=ICS, 2=ECS;
    facet tags 3=outer, 4=membrane, 5=interior) so it's a drop-in
    replacement for the uniform mesher.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile

import numpy as np
from mpi4py import MPI

import dolfinx
import gmsh

from fem_neuron.mesh.cylinder import (
    TAG_ICS, TAG_ECS, TAG_OUTER, TAG_MEMBRANE, TAG_INTERIOR,
)


@dataclass(frozen=True)
class GradedCylinderMeshSpec:
    """Spec for a gmsh-meshed cylindrical-ICS-in-box geometry with graded
    cell size in the ECS."""

    L_um: float                  # cylinder length along z
    radius_um: float             # cylinder radius
    ecs_pad_um: float            # outer box half-extent beyond cylinder
    h_membrane_um: float = 1.0   # target cell size near the membrane
    h_outer_um: float = 50.0     # target cell size at outer wall
    grade_distance_um: float | None = None
    """Distance over which cell size linearly grows from `h_membrane_um`
    to `h_outer_um`. None → use ecs_pad_um (so size hits its outer value
    right at the box wall)."""

    @property
    def box_x_half(self) -> float:
        return self.radius_um + self.ecs_pad_um

    @property
    def box_z_half(self) -> float:
        return self.L_um / 2.0 + self.ecs_pad_um


def cylinder_graded_to_xdmf(spec: GradedCylinderMeshSpec, out_stem: Path) -> Path:
    """Build a graded gmsh mesh and write a cgx-compatible XDMF pair.

    Returns the path to the cell-tags XDMF (same file holds facet tags too).
    """
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    mesh_path = out_stem.with_suffix(".xdmf")
    facets_path = out_stem.parent / f"{out_stem.name}_facets.xdmf"

    Bx = spec.box_x_half
    Bz = spec.box_z_half
    R = spec.radius_um
    L_half = spec.L_um / 2.0
    grade_d = spec.grade_distance_um if spec.grade_distance_um is not None else spec.ecs_pad_um

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)  # quiet
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    try:
        gmsh.model.add("graded_cylinder")

        # OCC primitives: outer box [-Bx, Bx]×[-Bx, Bx]×[-Bz, Bz] and
        # cylinder along z from -L/2 to +L/2 with radius R.
        box = gmsh.model.occ.addBox(-Bx, -Bx, -Bz, 2 * Bx, 2 * Bx, 2 * Bz)
        cyl = gmsh.model.occ.addCylinder(0.0, 0.0, -L_half, 0.0, 0.0, spec.L_um, R)

        # Boolean fragment: produces one solid for cyl, one for (box minus
        # cyl), with a shared interior surface (the membrane).
        frags, _frag_map = gmsh.model.occ.fragment([(3, box)], [(3, cyl)])
        gmsh.model.occ.synchronize()

        # Identify volumes by physical extent: ICS = cylinder (πR²L);
        # ECS = box-minus-cylinder (much larger). Both have COM near the
        # origin, so we use volume size as the discriminator.
        vol_ics = None
        vol_ecs = None
        for dim, tag in frags:
            if dim != 3:
                continue
            mass = gmsh.model.occ.getMass(3, tag)
            if vol_ics is None or mass < gmsh.model.occ.getMass(3, vol_ics):
                if vol_ics is not None:
                    # we have a smaller candidate — current one becomes ECS
                    vol_ecs = vol_ics
                vol_ics = tag
            else:
                vol_ecs = tag
        assert vol_ics is not None and vol_ecs is not None, (
            f"Couldn't identify ICS/ECS volumes among {frags!r}"
        )

        # Identify surfaces:
        #   - membrane = surfaces shared between the ICS volume and the ECS
        #     volume (i.e., adjacent to BOTH volumes)
        #   - outer wall = surfaces on the outer box (not shared)
        #   - interior = anything else (shouldn't exist after fragment)
        ics_surfs = set(s for _, s in gmsh.model.getBoundary([(3, vol_ics)], oriented=False))
        ecs_surfs = set(s for _, s in gmsh.model.getBoundary([(3, vol_ecs)], oriented=False))
        mem_surfs = sorted(ics_surfs & ecs_surfs)
        outer_surfs = sorted(ecs_surfs - ics_surfs)

        # Physical groups (cgx tag convention)
        gmsh.model.addPhysicalGroup(3, [vol_ics], TAG_ICS)
        gmsh.model.addPhysicalGroup(3, [vol_ecs], TAG_ECS)
        gmsh.model.addPhysicalGroup(2, mem_surfs, TAG_MEMBRANE)
        gmsh.model.addPhysicalGroup(2, outer_surfs, TAG_OUTER)

        # Size field: distance from the membrane surfaces, mapped through a
        # threshold to give h_membrane near the surface and h_outer far away.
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

        # Write .msh, then read into dolfinx to convert to XDMF.
        with tempfile.TemporaryDirectory() as tmp:
            msh_path = Path(tmp) / "graded.msh"
            gmsh.write(str(msh_path))

            mesh, ct, ft = dolfinx.io.gmshio.read_from_msh(
                str(msh_path), MPI.COMM_WORLD, gdim=3,
            )

        # Write XDMF in the same layout cgx expects: a single .xdmf with
        # mesh + cell tags + facet tags, plus a `_facets.xdmf` companion.
        ct.name = "ct"
        ft.name = "ft"
        with dolfinx.io.XDMFFile(MPI.COMM_WORLD, mesh_path, "w") as f:
            f.write_mesh(mesh)
            f.write_meshtags(ct, mesh.geometry)
            f.write_meshtags(ft, mesh.geometry)
        with dolfinx.io.XDMFFile(MPI.COMM_WORLD, facets_path, "w") as f:
            f.write_mesh(mesh)
            f.write_meshtags(ft, mesh.geometry)

        # Quick stats for the user (so they see what they got)
        n_cells = mesh.topology.index_map(mesh.topology.dim).size_local
        n_nodes = mesh.geometry.x.shape[0]
        print(
            f"[graded mesh] L={spec.L_um}µm, r={spec.radius_um}µm, "
            f"pad={spec.ecs_pad_um}µm; h={spec.h_membrane_um}→{spec.h_outer_um}µm "
            f"over {grade_d}µm; nodes={n_nodes}, cells={n_cells}"
        )

        return mesh_path
    finally:
        # gmsh.finalize() can spuriously raise "Could not get last error"
        # on shutdown if the gmsh logger has rolled over; the mesh has
        # already been written by this point so it's harmless.
        try:
            gmsh.finalize()
        except Exception:
            pass
