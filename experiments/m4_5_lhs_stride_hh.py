"""M4.5 perf: LHS-reuse stride sweep on a HH Y-junction.

Pre-M&S benchmark for ``config.solver.reassemble_lhs_every``.
Measures total wall-clock and final V_m at parent(0) under several
stride values:

  N=1   — reassemble every step (cgx default; today's baseline)
  N=2   — every other step
  N=5   — every 5th step
  N=10  — every 10th step

For HH the gating variables affect only the RHS — the LHS bilinear
form depends on concentrations (Nernst-Planck) and per-section cm,
which evolve slowly relative to dt. So large N should still produce
nearly-identical V_m. A divergent V_m is the warning sign that the
LHS coefficients aren't actually slow on this problem.

Usage::

    python -u examples/m4_5_lhs_stride_hh.py

Each run is independent (own gmsh model, own FEM solve). Output
is a small comparison table.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np


def run_yj_hh(reasm_every: int) -> tuple[float, float]:
    from fem_neuron import config
    from fem_neuron.mesh.branched import SectionPath
    from fem_neuron._validation.branched_compare import (
        BranchedScenario, run_fem_branched,
    )

    config.reset()
    config.solver.reassemble_lhs_every = reasm_every

    parent = SectionPath(
        points_um=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 100.0]]),
        diameter_um=10.0,
    )
    ch1 = SectionPath(
        points_um=np.array([[0.0, 0.0, 100.0], [80.0, 0.0, 100.0]]),
        diameter_um=10.0,
    )
    ch2 = SectionPath(
        points_um=np.array([[0.0, 0.0, 100.0], [-80.0, 0.0, 100.0]]),
        diameter_um=10.0,
    )
    scen = BranchedScenario(
        sections=[parent, ch1, ch2],
        Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
        e_leak_mV=-70.0, v_init_mV=-70.0,
        t_stop_ms=10.0, dt_ms=0.025,
        mechanism="hh",
        I_inj_nA=0.5,
        inj_position_um=(0.0, 0.0, 0.0),
        inj_radius_um=10.0,
        ecs_pad_um=200.0,
        sample_positions_um=(
            (0.0, 5.0, 0.0),       # parent proximal (injection)
            (0.0, 5.0, 100.0),     # parent distal
            (80.0, 5.0, 100.0),    # ch1 distal
        ),
    )
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix=f"m45_lhs_n{reasm_every}_") as tmp:
        res = run_fem_branched(scen, work_dir=Path(tmp))
    elapsed = time.time() - t0
    v_inj_final_mV = res.V_m_xt_V[0, -1] * 1e3
    return elapsed, v_inj_final_mV


def main():
    strides = [1, 2, 5, 10]
    rows = []
    for N in strides:
        print(f"\n{'='*60}\nrun: reassemble_lhs_every={N}\n{'='*60}")
        elapsed, v_final = run_yj_hh(N)
        print(f"  total wall: {elapsed:.1f}s, V_m at parent(0) t=10ms: {v_final:.3f} mV")
        rows.append((N, elapsed, v_final))

    print(f"\n{'='*60}\nSUMMARY\n{'='*60}")
    print(f"{'N':>3}  {'wall(s)':>10}  {'V_m parent(0) mV':>20}  speedup vs N=1")
    base_t = rows[0][1]
    base_v = rows[0][2]
    for N, t, v in rows:
        print(f"{N:>3}  {t:>10.1f}  {v:>20.3f}  {base_t/t:>14.2f}× "
              f"(ΔV_m={v-base_v:+.3f} mV)")


if __name__ == "__main__":
    raise SystemExit(main())
