"""M4 stage 3a: Y-junction branched cylinder.

Acceptance tests for `fem_neuron.mesh.branched` + `branched_compare`:
  - Geometry built correctly (one ICS solid, one ECS, connected).
  - Symmetry: identical children of a Y-junction give identical V_m.
  - Cable behavior: V_m decays from injection toward the branch.
  - End-to-end via the shim with a load_swc Y-junction morphology.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest


def _reset_shim_state(h):
    h._sections = []
    h._iclamps = []
    h._vectors = []
    h._v_init = None


@pytest.mark.slow
def test_y_junction_iclamp_symmetry():
    """Identical-diameter Y-junction with IClamp at the parent's proximal
    end → V_m at mirror points on the two children should match."""
    pytest.importorskip("dolfinx")
    pytest.importorskip("CGx")

    from fem_neuron.mesh.branched import SectionPath
    from fem_neuron._validation.branched_compare import (
        BranchedScenario, run_fem_branched,
    )

    parent = SectionPath(
        points_um=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 200.0]]),
        diameter_um=4.0,
    )
    ch1 = SectionPath(
        points_um=np.array([[0.0, 0.0, 200.0], [200.0, 0.0, 200.0]]),
        diameter_um=4.0,
    )
    ch2 = SectionPath(
        points_um=np.array([[0.0, 0.0, 200.0], [-200.0, 0.0, 200.0]]),
        diameter_um=4.0,
    )

    # Coarse-ish mesh to keep CI runtime down. Probes are taken at the
    # cylinder LATERAL surface (offset by r in y) since the membrane
    # locator finds the nearest membrane DOF.
    scen = BranchedScenario(
        sections=[parent, ch1, ch2],
        Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
        e_leak_mV=-70.0, v_init_mV=-70.0,
        t_stop_ms=20.0, dt_ms=1.0,
        mechanism="passive",
        I_inj_nA=0.5,
        inj_position_um=(0.0, 0.0, 0.0),
        inj_radius_um=10.0,
        ecs_pad_um=100.0,
        graded_h_membrane_um=2.5,
        graded_h_outer_um=40.0,
        graded_grade_distance_um=60.0,
        sample_positions_um=(
            (0.0, 2.0, 0.0),       # parent proximal (injection end)
            (0.0, 2.0, 200.0),     # parent distal (branch point)
            (100.0, 2.0, 200.0),   # mid-child1
            (-100.0, 2.0, 200.0),  # mid-child2 (mirror)
            (200.0, 2.0, 200.0),   # tip-child1
            (-200.0, 2.0, 200.0),  # tip-child2 (mirror)
        ),
    )
    with tempfile.TemporaryDirectory(prefix="fem_branched_") as tmp:
        res = run_fem_branched(scen, work_dir=Path(tmp))

    v_inj = res.V_m_xt_V[0, -1] * 1e3
    v_branch = res.V_m_xt_V[1, -1] * 1e3
    v_mid1 = res.V_m_xt_V[2, -1] * 1e3
    v_mid2 = res.V_m_xt_V[3, -1] * 1e3
    v_tip1 = res.V_m_xt_V[4, -1] * 1e3
    v_tip2 = res.V_m_xt_V[5, -1] * 1e3

    print(
        f"\nY-junction IClamp t_final V_m:\n"
        f"  injection (parent proximal): {v_inj:.3f} mV\n"
        f"  branch    (parent distal)  : {v_branch:.3f} mV\n"
        f"  mid-child1                 : {v_mid1:.3f} mV\n"
        f"  mid-child2                 : {v_mid2:.3f} mV\n"
        f"  tip-child1                 : {v_tip1:.3f} mV\n"
        f"  tip-child2                 : {v_tip2:.3f} mV"
    )

    # Symmetry: mirror points on the two children should match closely.
    # Allow 1 mV tolerance for mesh asymmetry / sampling jitter.
    assert abs(v_mid1 - v_mid2) < 1.0, (
        f"Mid-child V_m asymmetric: {v_mid1:.3f} vs {v_mid2:.3f} "
        f"(Δ = {v_mid1 - v_mid2:+.3f} mV)"
    )
    assert abs(v_tip1 - v_tip2) < 1.0, (
        f"Tip-child V_m asymmetric: {v_tip1:.3f} vs {v_tip2:.3f} "
        f"(Δ = {v_tip1 - v_tip2:+.3f} mV)"
    )

    # Cable behavior: V_m at injection should be at least as depolarized
    # as elsewhere (i.e., max V_m in absolute deflection lives at the
    # injection point).
    deflections = {
        "inj": abs(v_inj - (-70.0)),
        "branch": abs(v_branch - (-70.0)),
        "mid_ch": abs(v_mid1 - (-70.0)),
        "tip_ch": abs(v_tip1 - (-70.0)),
    }
    assert deflections["inj"] >= deflections["branch"] >= deflections["mid_ch"], (
        f"V_m deflection should decay along cable: {deflections}"
    )


@pytest.mark.slow
def test_y_junction_swc_end_to_end_through_shim(tmp_path):
    """Load a Y-junction SWC, drive through the shim, run on graded
    branched mesh end-to-end. Acceptance: V_m at mirror points of the
    two daughter branches matches.
    """
    pytest.importorskip("dolfinx")
    pytest.importorskip("CGx")
    from fem_neuron import h
    from fem_neuron.morphology import load_swc

    _reset_shim_state(h)

    # Y-junction SWC: one root, two daughter branches at right angles.
    # All same diameter (M4 stage 3a constraint).
    rows = [
        # id type x  y  z   r  parent
        (1,  1,  0.0,    0.0,    0.0,   2.0,  -1),  # root (soma — single point)
        (2,  3,  0.0,    0.0,   50.0,   2.0,   1),  # parent dendrite continues +z
        (3,  3,  0.0,    0.0,  100.0,   2.0,   2),
        (4,  3,  100.0,  0.0,  100.0,   2.0,   3),  # daughter1 +x
        (5,  3,  200.0,  0.0,  100.0,   2.0,   4),
        (6,  3, -100.0,  0.0,  100.0,   2.0,   3),  # daughter2 -x
        (7,  3, -200.0,  0.0,  100.0,   2.0,   6),
    ]
    swc_path = tmp_path / "y.swc"
    with open(swc_path, "w") as f:
        f.write("# id type x y z radius parent\n")
        for row in rows:
            f.write(" ".join(str(c) for c in row) + "\n")

    secs = load_swc(swc_path)
    assert len(secs) == 3, f"Expected soma + 2 daughters; got {len(secs)}"

    # Insert passive on every section
    for s in secs:
        s.Ra = 100.0
        s.cm = 1.0
        s.insert("pas")
        for seg in s:
            seg.pas.g = 1e-4   # → R_m = 10000 Ω·cm²
            seg.pas.e = -70.0

    # Identify daughters (the two children of the soma section)
    soma = next(s for s in secs if s._parent_section is None)
    daughters = [s for s in secs if s._parent_section is soma]
    assert len(daughters) == 2

    clamp = h.IClamp(soma(0.0))
    clamp.delay = 0.0; clamp.dur = 20.0; clamp.amp = 0.5

    # Sample mid-points of each daughter
    v1 = h.Vector().record(daughters[0](0.5)._ref_v)
    v2 = h.Vector().record(daughters[1](0.5)._ref_v)
    t_vec = h.Vector().record(h._ref_t)

    h.dt = 1.0
    h.finitialize(-70.0)
    h.continuerun(20.0)

    arr1 = np.asarray(v1.to_python())
    arr2 = np.asarray(v2.to_python())
    # By symmetry of the SWC (mirror daughters at +x and -x of the same parent),
    # V_m at their midpoints should match closely.
    diff = float(np.max(np.abs(arr1 - arr2)))
    assert diff < 1.0, (
        f"V_m at mirror daughter midpoints differs by up to {diff:.3f} mV "
        f"(should be << 1 mV for a symmetric Y)"
    )


def test_import3d_swc_read_loads_sections(tmp_path):
    """The HOC pattern h.Import3d_SWC_read().input(path).instantiate(None)
    should populate h._sections with connected sections."""
    from fem_neuron import h
    _reset_shim_state(h)

    rows = [
        (1, 1, 0.0, 0.0, 0.0, 5.0, -1),
        (2, 3, 0.0, 0.0, 50.0, 1.0, 1),
        (3, 3, 0.0, 50.0, 50.0, 1.0, 2),
    ]
    swc_path = tmp_path / "linear.swc"
    with open(swc_path, "w") as f:
        for r in rows:
            f.write(" ".join(str(c) for c in r) + "\n")

    importer = h.Import3d_SWC_read()
    importer.input(str(swc_path))
    importer.instantiate(None)

    # 3 SWC points → 1 section (linear chain) since there are no branches
    assert len(h._sections) == 1


def test_import3d_gui_pattern(tmp_path):
    """The wrapper pattern h.Import3d_GUI(importer, 0).instantiate(None)
    should also work and produce equivalent sections."""
    from fem_neuron import h
    _reset_shim_state(h)

    rows = [
        (1, 1, 0.0, 0.0, 0.0, 5.0, -1),
        (2, 3, 0.0, 0.0, 50.0, 2.0, 1),
        (3, 3, 100.0, 0.0, 50.0, 2.0, 2),   # branches off
        (4, 3, -100.0, 0.0, 50.0, 2.0, 2),  # branches off
    ]
    swc_path = tmp_path / "y.swc"
    with open(swc_path, "w") as f:
        for r in rows:
            f.write(" ".join(str(c) for c in r) + "\n")

    importer = h.Import3d_SWC_read()
    importer.input(str(swc_path))
    gui = h.Import3d_GUI(importer, 0)
    gui.instantiate(None)

    assert len(h._sections) == 3   # soma + 2 daughters


def test_import3d_neurolucida3_raises_not_implemented():
    from fem_neuron import h
    import pytest as _pt
    with _pt.raises(NotImplementedError, match="Neurolucida"):
        h.Import3d_Neurolucida3()
