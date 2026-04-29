"""M4.5 perf experiment: LHS-matrix reuse for passive scenarios.

Runs the M4 Y-junction passive scenario twice — once with full
re-assembly each step (cgx default), once with the LHS matrix
assembled at step 1 and reused for all subsequent steps. Reports
total wall time, per-step phase breakdown, and the V_m diff at
parent(0).

Hypothesis: for purely passive scenarios with constant-coefficient
leak and no gating variables, the bilinear form's matrix entries
don't change between steps — so re-assembling each step is wasteful.
The RHS vector still depends on phi_m_prev, so it must be rebuilt.

Output: prints both runs' phase tables; does NOT write any plots
(use m4_y_junction_compare.py for the canonical V_m/V_e plots).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np


def run_y_junction(reuse_lhs: bool):
    from fem_neuron.mesh.branched import SectionPath
    from fem_neuron._validation.branched_compare import (
        BranchedScenario, run_fem_branched,
    )

    parent = SectionPath(
        points_um=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 200.0]]), diameter_um=4.0,
    )
    ch1 = SectionPath(
        points_um=np.array([[0.0, 0.0, 200.0], [200.0, 0.0, 200.0]]), diameter_um=4.0,
    )
    ch2 = SectionPath(
        points_um=np.array([[0.0, 0.0, 200.0], [-200.0, 0.0, 200.0]]), diameter_um=4.0,
    )
    sample_positions_um = (
        (0.0, 2.0, 0.0),
        (0.0, 2.0, 200.0),
        (100.0, 2.0, 200.0),
        (-100.0, 2.0, 200.0),
        (200.0, 2.0, 200.0),
        (-200.0, 2.0, 200.0),
    )
    scen = BranchedScenario(
        sections=[parent, ch1, ch2],
        Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
        e_leak_mV=-70.0, v_init_mV=-70.0,
        t_stop_ms=50.0, dt_ms=0.5,
        mechanism="passive",
        I_inj_nA=0.5, inj_position_um=(0.0, 0.0, 0.0), inj_radius_um=10.0,
        ecs_pad_um=1000.0,
        graded_h_membrane_um=1.5,
        graded_h_outer_um=100.0,
        graded_grade_distance_um=300.0,
        sample_positions_um=sample_positions_um,
        outer_wall_bc="dirichlet",
        dirichlet_concentrations_at_wall=False,
        reuse_lhs_matrix=reuse_lhs,
    )
    with tempfile.TemporaryDirectory(prefix="perf_") as tmp:
        res = run_fem_branched(scen, work_dir=Path(tmp))
    return res


def main():
    print("\n" + "=" * 60)
    print("Run A: full reassembly each step (cgx default)")
    print("=" * 60)
    a = run_y_junction(reuse_lhs=False)
    parent0_a = a.V_m_xt_V[0, -1] * 1e3

    print("\n" + "=" * 60)
    print("Run B: LHS reuse (assemble at step 1 only)")
    print("=" * 60)
    b = run_y_junction(reuse_lhs=True)
    parent0_b = b.V_m_xt_V[0, -1] * 1e3

    print("\n=== Comparison at t_final ===")
    print(f"  parent(0) V_m: full={parent0_a:.4f} mV  reuse={parent0_b:.4f} mV  Δ={parent0_a - parent0_b:+.4f} mV")
    diffs = (np.abs(a.V_m_xt_V - b.V_m_xt_V) * 1e3).max(axis=1)
    for i, lbl in enumerate(["parent(0)", "parent(1)", "ch1(0.5)", "ch2(0.5)", "ch1(1)", "ch2(1)"]):
        print(f"  {lbl:>10}: max |Δ| over t = {diffs[i]:.4f} mV")


if __name__ == "__main__":
    main()
