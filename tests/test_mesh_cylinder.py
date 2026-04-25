"""Verify that `cylinder_to_xdmf` produces a cgx-loadable mesh with the right tags."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


def test_cylinder_mesh_has_expected_tags(tmp_path):
    """Build a small cylinder mesh and check ICS/ECS/membrane/outer tags exist."""
    pytest.importorskip("dolfinx")
    pytest.importorskip("gmsh")
    from mpi4py import MPI
    import dolfinx

    from fem_neuron.mesh import cylinder_to_xdmf
    from fem_neuron.mesh.cylinder import (
        CylinderMeshSpec,
        TAG_ICS,
        TAG_ECS,
        TAG_OUTER,
        TAG_MEMBRANE,
    )

    spec = CylinderMeshSpec(L_um=200.0, radius_um=2.0, ecs_pad_um=10.0, n_axial=20, n_lateral=8)
    out_stem = tmp_path / "cyl"
    mesh_path = cylinder_to_xdmf(spec, out_stem)
    facets_path = tmp_path / "cyl_facets.xdmf"

    # Reload via dolfinx and verify tag presence.
    with dolfinx.io.XDMFFile(MPI.COMM_WORLD, mesh_path, "r") as f:
        mesh = f.read_mesh(name="mesh")
        cell_tags = f.read_meshtags(mesh, name="ct")
    mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
    with dolfinx.io.XDMFFile(MPI.COMM_WORLD, facets_path, "r") as f:
        facet_tags = f.read_meshtags(mesh, name="ft")

    cell_values = np.unique(cell_tags.values)
    facet_values = np.unique(facet_tags.values)

    assert TAG_ICS in cell_values, f"ICS tag missing; got cell tags {cell_values}"
    assert TAG_ECS in cell_values, f"ECS tag missing; got cell tags {cell_values}"
    assert TAG_MEMBRANE in facet_values, f"membrane tag missing; got facet tags {facet_values}"
    assert TAG_OUTER in facet_values, f"outer tag missing; got facet tags {facet_values}"

    # Sanity: the ECS volume should be much bigger than the ICS volume.
    n_ics_cells = (cell_tags.values == TAG_ICS).sum()
    n_ecs_cells = (cell_tags.values == TAG_ECS).sum()
    assert n_ecs_cells > n_ics_cells, (
        f"expected ECS to dominate; got n_ICS={n_ics_cells}, n_ECS={n_ecs_cells}"
    )
