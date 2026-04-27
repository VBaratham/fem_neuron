"""M4.5 perf experiment: LHS-reassembly stride for HH (M3 single
compartment).

cgx's bilinear form has slow-varying coefficients (Nernst-Planck via
c_prev). HH gating affects only the RHS. So reassembling the LHS
every N>1 steps should be safe as long as concentrations don't drift
significantly within N·dt — and pays for itself quickly because
assembly is 87% of per-step time on our default config.

Sweeps reassemble_lhs_every ∈ {1, 5, 20, 50}. Reports total wall
time and the worst |V_m diff| vs the full-reassembly run.

Output: prints summary; does NOT touch any committed plots.
"""

from __future__ import annotations

import time
import tempfile
from pathlib import Path

import numpy as np


def run(reasm_every: int):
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
        reassemble_lhs_every=reasm_every,
    )
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"perf_hh_{reasm_every}_") as tmp:
        res = run_fem(scen, work_dir=Path(tmp))
    elapsed = time.perf_counter() - t0
    return res, elapsed


def main():
    print("\n=== M3 HH perf sweep: LHS reassembly stride ===")
    base, base_t = run(1)
    base_v = base.V_m_xt_V[0]   # V_m at sec(0) over time
    print(f"\n[reasm_every=1]  total wall = {base_t:6.1f} s  (full reassembly each step)")
    print(f"  V_m at sec(0): peak={base_v.max()*1e3:+.2f} mV, AHP={base_v.min()*1e3:+.2f} mV")

    for n in (5, 20, 50):
        res, elapsed = run(n)
        v = res.V_m_xt_V[0]
        max_diff_mV = float(np.max(np.abs(v - base_v)) * 1e3)
        peak = v.max() * 1e3
        ahp = v.min() * 1e3
        speedup = base_t / elapsed
        print(
            f"\n[reasm_every={n}]  total wall = {elapsed:6.1f} s  "
            f"speedup vs N=1: {speedup:.2f}x"
        )
        print(f"  V_m at sec(0): peak={peak:+.2f} mV, AHP={ahp:+.2f} mV")
        print(f"  worst |Δ V_m vs N=1| over the run: {max_diff_mV:.3f} mV")


if __name__ == "__main__":
    main()
