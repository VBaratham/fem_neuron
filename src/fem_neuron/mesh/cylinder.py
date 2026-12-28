"""Generate a 3D box mesh with a cylindrical sub-region tagged as ICS.

This is the 3D analog of cgx's unit-square test (which marks a sub-square as
ICS inside a bigger square). The tag convention matches cgx and the rest of
fem_neuron:
    cell tags : 1 = ICS, 2 = ECS
    facet tags: 3 = outer (box boundary), 4 = membrane (ICS↔ECS interface), 5 = interior

The cylinder boundary is stair-stepped: the membrane is whichever set of
internal facets has one ICS-cell neighbor and one ECS-cell neighbor. This
is geometrically rougher than a gmsh-cut cylinder, but avoids OCC boolean
quirks and is sufficient for cable-equation validation: errors decrease as
1/N as the box is refined, the same convergence the cable solution has.

Once gmsh-OCC quirks are sorted (or when we move to AMS-meshed SWC at M4),
swap this in for a smooth-boundary mesher; the rest of fem_neuron doesn't
care since it consumes the cgx-style XDMF pair.

Output is the cgx-expected XDMF pair:
    <stem>.xdmf       — mesh + cell tags
    <stem>_facets.xdmf — facet tags
Lengths in microns; cgx scales to meters via `mesh_conversion_factor: 1e-6`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from mpi4py import MPI

import dolfinx


TAG_ICS = 1
TAG_ECS = 2
TAG_OUTER = 3
TAG_MEMBRANE = 4
TAG_INTERIOR = 5


@dataclass(frozen=True)
class CylinderMeshSpec:
    L_um: float          # length of cylinder along z
    radius_um: float     # cylinder radius
    ecs_pad_um: float    # bounding-box half-extent beyond cylinder, all sides
    n_axial: int = 40    # box subdivisions along z (cylinder axis)
    n_lateral: int = 16  # box subdivisions along x and y

    @property
    def box_x_half(self) -> float:
        return self.radius_um + self.ecs_pad_um

    @property
    def box_z_half(self) -> float:
        return self.L_um / 2.0 + self.ecs_pad_um


def _cell_centroids(mesh: dolfinx.mesh.Mesh) -> np.ndarray:
    """Return cell centroids as an (N, 3) array."""
    tdim = mesh.topology.dim
    n_cells = mesh.topology.index_map(tdim).size_local + mesh.topology.index_map(tdim).num_ghosts
    cell_indices = np.arange(n_cells, dtype=np.int32)
    midpoints = dolfinx.mesh.compute_midpoints(mesh, tdim, cell_indices)
    return midpoints


def cylinder_to_xdmf(spec: CylinderMeshSpec, out_stem: Path) -> Path:
    """Write a 3D box-with-cylinder-ICS mesh as a cgx-compatible XDMF pair."""
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    mesh_path = out_stem.with_suffix(".xdmf")
    facets_path = out_stem.parent / f"{out_stem.name}_facets.xdmf"

    Bx = spec.box_x_half
    Bz = spec.box_z_half
    R = spec.radius_um
    L_half = spec.L_um / 2.0

    comm = MPI.COMM_WORLD
    mesh = dolfinx.mesh.create_box(
        comm,
        [np.array([-Bx, -Bx, -Bz]), np.array([Bx, Bx, Bz])],
        [spec.n_lateral, spec.n_lateral, spec.n_axial],
        cell_type=dolfinx.mesh.CellType.tetrahedron,
        ghost_mode=dolfinx.mesh.GhostMode.shared_facet,
    )

    tdim = mesh.topology.dim
    fdim = tdim - 1
    mesh.topology.create_entities(tdim)
    mesh.topology.create_entities(fdim)
    mesh.topology.create_connectivity(tdim, fdim)
    mesh.topology.create_connectivity(fdim, tdim)

    # ---------------- cell tags ----------------
    centroids = _cell_centroids(mesh)
    n_cells = centroids.shape[0]
    in_cyl = (centroids[:, 0] ** 2 + centroids[:, 1] ** 2 <= R ** 2) & (
        np.abs(centroids[:, 2]) <= L_half
    )
    if mesh.comm.allreduce(int(in_cyl.sum()), op=MPI.SUM) == 0:
        raise ValueError(
            f"Uniform cylinder mesh has no cells inside the cylinder "
            f"(radius {R:.3g} µm, box half-width {Bx:.3g} µm, "
            f"n_lateral={spec.n_lateral}): the lateral cell size is too coarse "
            f"for the box. Reduce ecs_pad_um, raise n_lateral, or use the "
            f"graded mesher."
        )
    cell_marker = np.where(in_cyl, TAG_ICS, TAG_ECS).astype(np.int32)
    cell_tags = dolfinx.mesh.meshtags(
        mesh, tdim, np.arange(n_cells, dtype=np.int32), cell_marker
    )
    cell_tags.name = "ct"

    # ---------------- facet tags ----------------
    n_facets = mesh.topology.index_map(fdim).size_local + mesh.topology.index_map(fdim).num_ghosts
    facet_marker = np.full(n_facets, TAG_INTERIOR, dtype=np.int32)

    # Outer = exterior of the bounding box.
    outer_facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
    facet_marker[outer_facets] = TAG_OUTER

    # Membrane = internal facets whose two adjacent cells have different tags.
    f_to_c = mesh.topology.connectivity(fdim, tdim)
    for f in range(n_facets):
        cells = f_to_c.links(f)
        if len(cells) == 2:
            c0, c1 = cells[0], cells[1]
            if cell_marker[c0] != cell_marker[c1]:
                facet_marker[f] = TAG_MEMBRANE

    facet_tags = dolfinx.mesh.meshtags(
        mesh, fdim, np.arange(n_facets, dtype=np.int32), facet_marker
    )
    facet_tags.name = "ft"

    # ---------------- write ----------------
    # Write both cell tags and facet tags into the same file as well as a
    # separate facets-only file. cgx picks `ct_name="ct", ft_name="ft"` only
    # when mesh_file == facet_file (or "square" is in the path); the unified
    # file is what we point cgx at via both `cell_tag_file` and
    # `facet_tag_file`. The `<stem>_facets.xdmf` companion is kept for
    # external tools / debug.
    with dolfinx.io.XDMFFile(comm, mesh_path, "w") as f:
        f.write_mesh(mesh)
        f.write_meshtags(cell_tags, mesh.geometry)
        f.write_meshtags(facet_tags, mesh.geometry)
    with dolfinx.io.XDMFFile(comm, facets_path, "w") as f:
        f.write_mesh(mesh)
        f.write_meshtags(facet_tags, mesh.geometry)

    return mesh_path
