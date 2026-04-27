"""Minimal Y-junction MPI smoke test for diagnosing the hang.

Small mesh (pad=100, h=2.5) + short sim (10 timesteps) so each
iteration of the debug cycle is fast.
"""

from __future__ import annotations

import sys, time, tempfile
from pathlib import Path
import numpy as np
from mpi4py import MPI

COMM = MPI.COMM_WORLD
RANK = COMM.rank


def log(msg: str):
    print(f"[r{RANK} {time.time()-_t0:6.2f}s] {msg}", flush=True)


_t0 = time.time()


def main():
    log("entering main")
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
    samples = (
        (0.0, 2.0, 0.0),
        (0.0, 2.0, 200.0),
        (200.0, 2.0, 200.0),
        (-200.0, 2.0, 200.0),
    )
    scen = BranchedScenario(
        sections=[parent, ch1, ch2],
        Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
        e_leak_mV=-70.0, v_init_mV=-70.0,
        t_stop_ms=5.0, dt_ms=0.5,
        mechanism="passive",
        I_inj_nA=0.5,
        inj_position_um=(0.0, 0.0, 0.0),
        inj_radius_um=10.0,
        ecs_pad_um=100.0,
        graded_h_membrane_um=2.5,
        graded_h_outer_um=40.0,
        graded_grade_distance_um=60.0,
        sample_positions_um=samples,
        probe_positions_um=tuple(
            (0.0, float(r), 100.0) for r in (10.0, 30.0, 60.0)
        ),
        outer_wall_bc="dirichlet",
        dirichlet_concentrations_at_wall=False,
    )
    log("scenario built")

    if RANK == 0:
        tmp = tempfile.mkdtemp(prefix="mpi_y_min_")
    else:
        tmp = None
    tmp = COMM.bcast(tmp, root=0)
    log(f"work_dir = {tmp}")

    log("calling run_fem_branched")
    res = run_fem_branched(scen, work_dir=Path(tmp))
    log(f"run_fem_branched returned, V_m_xt_V shape = {res.V_m_xt_V.shape}")

    if RANK == 0:
        for i, lbl in enumerate(["parent(0)", "branch", "ch1(1)", "ch2(1)"]):
            v = res.V_m_xt_V[i, -1] * 1e3
            log(f"  {lbl}: V_m at t_final = {v:.3f} mV")
    COMM.Barrier()
    log("done")


if __name__ == "__main__":
    main()
