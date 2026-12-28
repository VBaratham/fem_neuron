"""Tests for per-section gamma_tags in the branched mesher.

Validates the M6.5 per-section heterogeneity prep:
- `BranchedMeshSpec.membrane_tags` returns the correct list under
  both legacy (single bulk tag) and per-section (one tag per
  SectionPath) configurations.
- The branched mesher actually emits the per-section physical
  groups when asked.

The full FEM dispatch (instantiating per-section IonicModel
instances scoped to each tag) is exercised by
`experiments/m6_per_section_smoke.py` (slow; not in the unit suite).
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import pytest


def test_membrane_tags_default_legacy():
    from fem_neuron.mesh.branched import BranchedMeshSpec, SectionPath, TAG_MEMBRANE_BASE

    parent = SectionPath(
        points_um=np.array([[0, 0, 0], [0, 0, 50]], dtype=float),
        diameter_um=10.0,
    )
    spec = BranchedMeshSpec(sections=[parent], ecs_pad_um=20.0)
    # Default: one bulk tag (TAG_MEMBRANE = 4).
    assert spec.membrane_tags == [4]


def test_membrane_tags_per_section():
    from fem_neuron.mesh.branched import BranchedMeshSpec, SectionPath, TAG_MEMBRANE_BASE

    parent = SectionPath(
        points_um=np.array([[0, 0, 0], [0, 0, 50]], dtype=float),
        diameter_um=10.0,
    )
    child = SectionPath(
        points_um=np.array([[0, 0, 50], [50, 0, 50]], dtype=float),
        diameter_um=10.0,
    )
    grandchild = SectionPath(
        points_um=np.array([[50, 0, 50], [50, 50, 50]], dtype=float),
        diameter_um=10.0,
    )
    spec = BranchedMeshSpec(
        sections=[parent, child, grandchild],
        ecs_pad_um=20.0,
        per_section_tags=True,
    )
    assert spec.membrane_tags == [
        TAG_MEMBRANE_BASE,        # 100
        TAG_MEMBRANE_BASE + 1,    # 101
        TAG_MEMBRANE_BASE + 2,    # 102
    ]


def test_section_path_legacy_uniform_diameter():
    """Backwards-compat: `SectionPath(diameter_um=10.0)` still works and
    broadcasts to a uniform per-point diameter array."""
    from fem_neuron.mesh.branched import SectionPath

    pts = np.array([[0, 0, 0], [0, 0, 50]], dtype=float)
    sec = SectionPath(points_um=pts, diameter_um=8.0)
    assert sec.diameters_um.tolist() == [8.0, 8.0]
    assert not sec.is_tapered
    assert sec.max_diameter_um == 8.0


def test_section_path_per_point_diameters():
    """Per-point diameters work and `is_tapered` flips when they differ."""
    from fem_neuron.mesh.branched import SectionPath

    pts = np.array([[0, 0, 0], [0, 0, 100]], dtype=float)
    sec = SectionPath(points_um=pts, diameters_um=np.array([20.0, 5.0]))
    assert sec.diameters_um.tolist() == [20.0, 5.0]
    assert sec.is_tapered
    assert sec.max_diameter_um == 20.0


def test_section_path_rejects_bad_inputs():
    """Length-mismatched diameters / negative diameters / no diameter should
    all raise ValueError."""
    from fem_neuron.mesh.branched import SectionPath

    pts = np.array([[0, 0, 0], [0, 0, 50]], dtype=float)
    with pytest.raises(ValueError, match="diameters_um shape"):
        SectionPath(points_um=pts, diameters_um=np.array([10.0, 5.0, 2.0]))
    with pytest.raises(ValueError, match="must be positive"):
        SectionPath(points_um=pts, diameters_um=np.array([10.0, -1.0]))
    with pytest.raises(ValueError, match="needs either"):
        SectionPath(points_um=pts)


def test_tapered_section_meshes_without_error(tmp_path: Path):
    """Build a single-section spec with a tapered diameter and confirm the
    mesher generates a mesh (uses `addCone` internally instead of
    `addCylinder`)."""
    from fem_neuron.mesh.branched import (
        BranchedMeshSpec, SectionPath, cylinder_branched_to_xdmf,
    )

    pts = np.array([[0, 0, 0], [0, 0, 100]], dtype=float)
    sec = SectionPath(points_um=pts, diameters_um=np.array([20.0, 5.0]))  # tapered
    spec = BranchedMeshSpec(
        sections=[sec], ecs_pad_um=30.0,
        h_membrane_um=4.0, h_outer_um=15.0,
    )
    mesh_stem = tmp_path / "tapered"
    mesh_path = cylinder_branched_to_xdmf(spec, mesh_stem)
    assert mesh_path.exists()


def test_mesher_emits_per_section_tags():
    """Build a 2-section branched mesh with `per_section_tags=True` and
    verify the resulting facet markers include per-section membrane
    tags (one per section), plus the outer-wall tag."""
    from fem_neuron.mesh.branched import (
        BranchedMeshSpec, SectionPath, cylinder_branched_to_xdmf,
    )
    import dolfinx
    from dolfinx.io import XDMFFile
    from mpi4py import MPI

    parent = SectionPath(
        points_um=np.array([[0, 0, 0], [0, 0, 50]], dtype=float),
        diameter_um=10.0,
    )
    child = SectionPath(
        points_um=np.array([[0, 0, 50], [50, 0, 50]], dtype=float),
        diameter_um=10.0,
    )
    spec = BranchedMeshSpec(
        sections=[parent, child],
        ecs_pad_um=30.0,
        h_membrane_um=4.0,
        h_outer_um=10.0,
        per_section_tags=True,
    )

    with tempfile.TemporaryDirectory(prefix="per_sec_test_") as tmp:
        mesh_stem = Path(tmp) / "branched"
        cylinder_branched_to_xdmf(spec, mesh_stem)
        facets_path = mesh_stem.parent / f"{mesh_stem.name}_facets.xdmf"
        with XDMFFile(MPI.COMM_WORLD, facets_path, "r") as f:
            mesh = f.read_mesh()
            mesh.topology.create_connectivity(2, 3)
            ft = f.read_meshtags(mesh, name="ft")
        unique_tags = sorted(set(int(v) for v in ft.values))
        # Outer wall tag (3) + per-section membrane tags (100, 101).
        for expected in (3, 100, 101):
            assert expected in unique_tags, (
                f"Tag {expected} missing; got {unique_tags}"
            )


def test_soma_keeps_its_membrane_when_children_start_inside_it():
    """Children whose paths start at the soma's center must not claim its
    surface (they did when faces went to the nearest centerline)."""
    import gmsh
    from fem_neuron.config import config
    from fem_neuron.mesh.branched import (
        BranchedMeshSpec, SectionPath, TAG_MEMBRANE_BASE, cylinder_branched_to_xdmf,
    )

    soma = SectionPath(np.array([[0, 0, 0], [0, 0, 10.0]]), diameter_um=24.0)
    axon = SectionPath(np.array([[0, 0, 5.0], [0, 30.0, 5.0]]), diameter_um=3.0)
    buried = SectionPath(np.array([[0, 0, 5.0], [-8.0, 0, 5.0]]), diameter_um=2.0)
    with config.override({"mesh": {"primitive_shape": "polygonal_prism"}}), \
            tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as mp:
        mp.setenv("FEM_NEURON_MESH_CACHE", tmp)
        spec = BranchedMeshSpec(sections=[soma, axon, buried], ecs_pad_um=20.0,
                                h_membrane_um=3.0, h_outer_um=20.0, per_section_tags=True)
        cylinder_branched_to_xdmf(spec, Path(tmp) / "m")
        msh, = Path(tmp).glob("*.msh")
        gmsh.initialize()   # the dolfinx reader finalized it
        gmsh.open(str(msh))
        area = {}
        ntags, coords, _ = gmsh.model.mesh.getNodes()
        xyz = dict(zip(ntags.tolist(), coords.reshape(-1, 3)))
        for _, p in gmsh.model.getPhysicalGroups(2):
            for e in gmsh.model.getEntitiesForPhysicalGroup(2, p):
                t = gmsh.model.mesh.getElementsByType(2, e)[1].tolist()
                x = np.array([xyz[n] for n in t]).reshape(-1, 3, 3)
                area[p] = area.get(p, 0.0) + 0.5 * np.linalg.norm(
                    np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1).sum()
        gmsh.finalize()
    n = 12
    soma_area = 2 * 0.5 * n * 12**2 * np.sin(2 * np.pi / n) + n * 24 * np.sin(np.pi / n) * 10
    assert area[TAG_MEMBRANE_BASE] == pytest.approx(soma_area, rel=0.02)
    # Exposed length ~18 µm plus the end cap.
    assert area[TAG_MEMBRANE_BASE + 1] == pytest.approx(np.pi * 3 * 18.3 + np.pi * 1.5**2, rel=0.06)
    assert TAG_MEMBRANE_BASE + 2 not in area   # wholly inside the soma
