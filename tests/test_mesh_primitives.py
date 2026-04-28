"""Tests for the primitive_shape config switch in the branched mesher."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from fem_neuron import config


@pytest.fixture(autouse=True)
def _reset_config():
    config.reset()
    yield
    config.reset()


@pytest.mark.slow
def test_polygonal_prism_y_junction_meshes():
    """polygonal_prism mode produces a valid mesh on a Y-junction."""
    pytest.importorskip("gmsh")
    pytest.importorskip("dolfinx")

    from fem_neuron.mesh.branched import (
        BranchedMeshSpec, SectionPath, cylinder_branched_to_xdmf,
    )

    # Same shape as the existing Y-junction test, modest size for CI.
    parent = SectionPath(
        points_um=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 100.0]]),
        diameter_um=4.0,
    )
    ch1 = SectionPath(
        points_um=np.array([[0.0, 0.0, 100.0], [80.0, 0.0, 100.0]]),
        diameter_um=4.0,
    )
    ch2 = SectionPath(
        points_um=np.array([[0.0, 0.0, 100.0], [-80.0, 0.0, 100.0]]),
        diameter_um=4.0,
    )

    config.mesh.primitive_shape = "polygonal_prism"
    config.mesh.cross_section_n = 12

    spec = BranchedMeshSpec(
        sections=[parent, ch1, ch2],
        ecs_pad_um=80.0,
        h_membrane_um=2.5,
        h_outer_um=30.0,
        grade_distance_um=40.0,
    )
    with tempfile.TemporaryDirectory(prefix="fem_prism_") as tmp:
        mesh_path = cylinder_branched_to_xdmf(spec, Path(tmp) / "branched")
        # The mesh wrote to disk; sanity-check it loads.
        from mpi4py import MPI
        import dolfinx
        with dolfinx.io.XDMFFile(MPI.COMM_WORLD, str(mesh_path), "r") as f:
            mesh = f.read_mesh(name="mesh")
        assert mesh.topology.dim == 3
        # Some elements expected.
        n_cells = mesh.topology.index_map(3).size_local
        assert n_cells > 100, f"Polygonal-prism Y-junction has only {n_cells} tets — mesh build looks degenerate"


def test_primitive_shape_switch_default_unchanged():
    """Just-imported config has primitive_shape='cylinder_cone'."""
    assert config.mesh.primitive_shape == "cylinder_cone"


def test_primitive_shape_invalid_value_rejected():
    with pytest.raises(ValueError):
        config.mesh.primitive_shape = "invalid_shape"
