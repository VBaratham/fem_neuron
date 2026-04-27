"""M4.5 perf experiment: how much is KSP warm-start saving us?

cgx's default `nonzero_init_guess=True` means each step's GMRES solve
starts from the previous step's solution rather than zero. We've
been getting this for free. This experiment quantifies the savings
by explicitly disabling it.

Compares M3 HH at full LHS reassembly each step:
  - warm = True (cgx default; previous solution as initial guess)
  - warm = False (zero initial guess every step; classical GMRES)

Both at rtol=1e-8 to isolate the warm-start effect from any rtol
relaxation. Reports total wall, V_m peak (must match — warm-start
shouldn't change the converged solution), and the average KSP
iteration count.
"""

from __future__ import annotations

import time
import tempfile
from pathlib import Path

import numpy as np


def run(warm_start: bool):
    from fem_neuron._validation import CylinderScenario, run_fem
    scen = CylinderScenario(
        L_um=20.0, diam_um=20.0,
        Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
        e_leak_mV=-70.0, v_init_mV=-65.0,
        t_stop_ms=20.0, dt_ms=0.025,
        sample_x_norm=(0.0, 0.5, 1.0),
        I_inj_nA=0.5, inj_x_norm=0.5, inj_extent_norm=0.5,
        ecs_pad_um=80.0,
        use_graded_mesh=True,
        graded_h_membrane_um=1.5,
        graded_h_outer_um=40.0,
        graded_grade_distance_um=40.0,
        mechanism="hh",
        direct_solver=False,
        # ISOLATE: full LHS reassembly + cgx-default rtol.
        reassemble_lhs_every=1,
        ksp_nonzero_initial_guess=warm_start,
    )
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"perf_warm_{warm_start}_") as tmp:
        res = run_fem(scen, work_dir=Path(tmp))
    elapsed = time.perf_counter() - t0
    return res, elapsed


def main():
    print("\n=== M3 HH warm-start sweep (full LHS reassembly each step) ===")

    base, base_t = run(warm_start=True)
    base_v = base.V_m_xt_V[0]
    print(f"\n[warm=True (cgx default)]  total wall = {base_t:6.1f} s")
    print(f"  V_m at sec(0): peak={base_v.max()*1e3:+.2f} mV, AHP={base_v.min()*1e3:+.2f} mV")

    cold, cold_t = run(warm_start=False)
    cold_v = cold.V_m_xt_V[0]
    max_diff_mV = float(np.max(np.abs(cold_v - base_v)) * 1e3)
    speedup = cold_t / base_t  # warm should be FASTER, so this is the cost of disabling
    print(f"\n[warm=False (cold every step)]  total wall = {cold_t:6.1f} s")
    print(f"  V_m at sec(0): peak={cold_v.max()*1e3:+.2f} mV, AHP={cold_v.min()*1e3:+.2f} mV")
    print(f"  worst |Δ V_m vs warm=True|: {max_diff_mV:.4f} mV (should be ~0)")
    print(f"  warm-start currently saves: {speedup:.2f}× (cold wall / warm wall)")


if __name__ == "__main__":
    main()
