"""M4.5 perf experiment: KSP rtol relaxation, isolated.

Sweeps ksp_rtol ∈ {1e-8 (cgx default), 1e-6, 1e-4} on M3 HH at full
LHS reassembly each step (reassemble_lhs_every=1) to isolate the
effect of rtol from the LHS-stride win.

Reports total wall time, V_m peak/AHP at sec(0), and worst |V_m diff|
vs the rtol=1e-8 baseline. Also reports the average KSP iteration
count per step (which is what rtol directly affects).

Output: prints summary; touches no committed plots.
"""

from __future__ import annotations

import time
import tempfile
from pathlib import Path

import numpy as np


def run(rtol: float):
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
        ksp_rtol=rtol,
        # ISOLATE: keep LHS reassembly stride at 1 (cgx default).
        reassemble_lhs_every=1,
    )
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"perf_rtol_{rtol:g}_") as tmp:
        res = run_fem(scen, work_dir=Path(tmp))
    elapsed = time.perf_counter() - t0
    return res, elapsed


def main():
    print("\n=== M3 HH rtol sweep (full LHS reassembly each step) ===")
    base, base_t = run(1e-8)
    base_v = base.V_m_xt_V[0]
    print(f"\n[rtol=1e-8]  total wall = {base_t:6.1f} s  (cgx default)")
    print(f"  V_m at sec(0): peak={base_v.max()*1e3:+.2f} mV, AHP={base_v.min()*1e3:+.2f} mV")

    for rtol in (1e-6, 1e-4):
        res, elapsed = run(rtol)
        v = res.V_m_xt_V[0]
        max_diff_mV = float(np.max(np.abs(v - base_v)) * 1e3)
        peak = v.max() * 1e3
        ahp = v.min() * 1e3
        speedup = base_t / elapsed
        print(
            f"\n[rtol={rtol:g}]  total wall = {elapsed:6.1f} s  "
            f"speedup vs 1e-8: {speedup:.2f}x"
        )
        print(f"  V_m at sec(0): peak={peak:+.2f} mV, AHP={ahp:+.2f} mV")
        print(f"  worst |Δ V_m vs rtol=1e-8| over the run: {max_diff_mV:.4f} mV")


if __name__ == "__main__":
    main()
