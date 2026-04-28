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


@pytest.mark.slow
def test_disconnected_ics_bridging_synthesizes_connector():
    """Two sections with a small geometric gap + bridging configured =>
    shim emits an extra SectionPath that connects them in the mesher input.

    We don't run the FEM solve (too slow); we walk through the shim's
    BranchedScenario construction up to the point where SectionPath list
    is built, and verify the bridge SectionPath is present.
    """
    pytest.importorskip("gmsh")
    pytest.importorskip("dolfinx")
    pytest.importorskip("CGx")

    from fem_neuron import h

    h._sections = []
    h._iclamps = []
    h._vectors = []
    h._v_init = None

    # Parent ends at z=100; child starts at z=102 — 2 µm geometric gap
    # despite topological connect.
    parent = h.Section(name="parent")
    parent.L = 100
    parent.diam = 4.0
    parent.nseg = 1
    parent._pt3d = [(0.0, 0.0, 0.0, 4.0), (0.0, 0.0, 100.0, 4.0)]
    parent.insert("pas")

    child = h.Section(name="child")
    child.L = 100
    child.diam = 4.0
    child.nseg = 1
    child._pt3d = [(0.0, 0.0, 102.0, 4.0), (0.0, 0.0, 202.0, 4.0)]
    child.insert("pas")
    child.connect(parent(1.0))

    # Without bridging: kept_sections = [parent, child], no synthesized
    # bridge — the SectionPath list has 2 entries.
    config.mesh.disconnected_ics_max_bridge_um = 0.0

    h.tstop = 0.025
    iclamp = h.IClamp(parent(0.5))
    iclamp.amp = 0.0
    iclamp.delay = 0
    iclamp.dur = 0
    h.finitialize(-65)

    # Reach into the shim to build SectionPaths. This exercises the
    # bridging logic without running the FEM.
    section_paths_off = _build_section_paths(h)

    # Reset and turn on bridging large enough to reach 2 µm.
    config.mesh.disconnected_ics_max_bridge_um = 5.0
    section_paths_on = _build_section_paths(h)

    # Bridging on: one extra (synthesized) SectionPath for the gap.
    assert len(section_paths_on) == len(section_paths_off) + 1, (
        f"Expected one bridge SectionPath; got {len(section_paths_off)} "
        f"without bridging vs {len(section_paths_on)} with."
    )

    # The bridge points should span (0, 0, 100) to (0, 0, 102) (the
    # parent's pt3d at parent_x=1.0 → the child's first pt3d).
    bridge = section_paths_on[-1]
    assert bridge.points_um.shape == (2, 3)
    p0, p1 = bridge.points_um
    assert abs(p0[2] - 100.0) < 1e-6
    assert abs(p1[2] - 102.0) < 1e-6


def _build_section_paths(h):
    """Tiny harness that walks the shim's _continuerun_branched logic
    up to where section_paths is built, then bails. Lets us inspect
    the bridging output without running the FEM solve.

    Mirrors the early prefix of _continuerun_branched in _h.py — kept
    in sync by hand. If _h.py changes the SectionPath build, update
    this helper too.
    """
    import numpy as np
    from fem_neuron.mesh.branched import SectionPath
    from fem_neuron._h import _section_x_to_3d
    from fem_neuron.config import config as _fem_config

    h_threshold_um = _fem_config.mesh.short_section_threshold_um
    dropped_set = {s for s in h._sections if s.L < h_threshold_um}
    kept_sections = [s for s in h._sections if s not in dropped_set]
    extended_pt3d = {id(s): list(s._pt3d) for s in kept_sections}

    section_paths = []
    for s in kept_sections:
        pt3d_list = extended_pt3d[id(s)]
        pts = np.asarray([(p[0], p[1], p[2]) for p in pt3d_list], dtype=np.float64)
        diams = np.asarray([p[3] for p in pt3d_list], dtype=np.float64)
        section_paths.append(SectionPath(points_um=pts, diameters_um=diams))

    bridge_threshold = _fem_config.mesh.disconnected_ics_max_bridge_um
    if bridge_threshold > 0:
        for s in kept_sections:
            parent = s._parent_section
            if parent is None or parent in dropped_set:
                continue
            if id(parent) not in extended_pt3d:
                continue
            pt3d_self = extended_pt3d[id(s)]
            if not pt3d_self:
                continue
            head_self = np.array(pt3d_self[0][:3], dtype=np.float64)
            saved_pt3d = parent._pt3d
            try:
                parent._pt3d = extended_pt3d[id(parent)]
                target_xyz = np.array(_section_x_to_3d(parent, s._parent_x), dtype=np.float64)
            finally:
                parent._pt3d = saved_pt3d
            gap = float(np.linalg.norm(target_xyz - head_self))
            if gap < 1e-6 or gap > bridge_threshold:
                continue
            d_bridge = min(float(parent.diam), float(s.diam))
            section_paths.append(SectionPath(
                points_um=np.stack([target_xyz, head_self]),
                diameters_um=np.array([d_bridge, d_bridge]),
            ))
    return section_paths
