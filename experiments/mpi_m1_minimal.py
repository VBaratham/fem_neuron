"""Minimal MPI smoke test: M1 IClamp with uniform mesh.

Smaller and simpler than the M4 Y-junction test:
  - cylinder_to_xdmf builds the mesh via dolfinx.mesh.create_box
    (MPI-aware natively, no gmsh OCC dance).
  - One section (single cable), one IClamp at the end.

Print-instrumented at every collective so we can identify exactly
where MPI deadlocks if it does.

Run with:
  conda run --no-capture-output -n fem_neuron-env mpiexec -n 2 \\
      python -u examples/mpi_m1_minimal.py
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from mpi4py import MPI

COMM = MPI.COMM_WORLD
RANK = COMM.rank
SIZE = COMM.size


def log(msg: str):
    """Print + flush, prefixed with rank."""
    print(f"[rank {RANK}/{SIZE}] {time.time():.3f} {msg}", flush=True)


def main():
    log("entering main")
    from fem_neuron._validation import CylinderScenario, run_fem

    scen = CylinderScenario(
        L_um=200.0, diam_um=10.0,         # short cable to keep mesh small
        Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
        e_leak_mV=-70.0, v_init_mV=-70.0,
        t_stop_ms=5.0, dt_ms=0.5,         # 10 timesteps, fast
        sample_x_norm=(0.0, 0.5, 1.0),
        I_inj_nA=0.5, inj_x_norm=0.05, inj_extent_norm=0.10,
        n_lateral=10, ecs_pad_um=50.0,
        direct_solver=False,
    )
    log(f"scenario built: L={scen.L_um}µm, d={scen.diam_um}µm, n_steps={int(scen.t_stop_ms / scen.dt_ms)}")

    # Shared work_dir via rank 0 mkdtemp + bcast.
    if RANK == 0:
        tmp = tempfile.mkdtemp(prefix="mpi_m1_")
    else:
        tmp = None
    tmp = COMM.bcast(tmp, root=0)
    log(f"shared work_dir = {tmp}")
    COMM.Barrier()
    log("post-Barrier (everyone has the path)")

    log("calling run_fem ...")
    res = run_fem(scen, work_dir=Path(tmp))
    log(f"run_fem returned: V_m_xt_V shape = {res.V_m_xt_V.shape}")

    if RANK == 0:
        v_at_inj = res.V_m_xt_V[0, -1] * 1e3
        v_at_mid = res.V_m_xt_V[1, -1] * 1e3
        v_at_dis = res.V_m_xt_V[2, -1] * 1e3
        log(f"V_m at t_final: sec(0)={v_at_inj:.3f}  sec(0.5)={v_at_mid:.3f}  sec(1)={v_at_dis:.3f} mV")

    COMM.Barrier()
    log("done")


if __name__ == "__main__":
    main()
