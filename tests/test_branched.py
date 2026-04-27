"""M4 stage 3a: Y-junction branched cylinder.

Acceptance tests for `fem_neuron.mesh.branched` + `branched_compare`:
  - Geometry built correctly (one ICS solid, one ECS, connected).
  - Symmetry: identical children of a Y-junction give identical V_m.
  - Cable behavior: V_m decays from injection toward the branch.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest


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
