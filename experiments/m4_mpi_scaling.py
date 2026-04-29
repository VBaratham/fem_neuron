"""M4.5 MPI scaling sweep: how does Y-junction wall time scale with rank count?

Runs the M4 Y-junction passive scenario at mpiexec -n ∈ {1, 2, 4, 8}
on this machine (Apple M2: 4 perf + 4 efficiency cores). Reports
total wall time and computes speedup vs n=1.

Each child run is launched as a fresh `mpiexec -n <N>` subprocess —
the parent process orchestrates, doesn't itself use MPI.

Usage (parent process, single Python invocation):
  conda run --no-capture-output -n fem_neuron-env python -u examples/m4_mpi_scaling.py
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path


# Mini script run as the worker under mpiexec. Computes V_m at parent(0)
# at t_final + reports its rank-0 wall time. Stays small + self-contained
# so we can interpret its stdout cleanly.
WORKER = r'''
import time, tempfile, sys
from pathlib import Path
import numpy as np
from mpi4py import MPI

t0 = time.time()
comm = MPI.COMM_WORLD
RANK = comm.rank
SIZE = comm.size

from fem_neuron.mesh.branched import SectionPath
from fem_neuron._validation.branched_compare import (
    BranchedScenario, run_fem_branched,
)
parent = SectionPath(
    points_um=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 200.0]]), diameter_um=4.0)
ch1 = SectionPath(
    points_um=np.array([[0.0, 0.0, 200.0], [200.0, 0.0, 200.0]]), diameter_um=4.0)
ch2 = SectionPath(
    points_um=np.array([[0.0, 0.0, 200.0], [-200.0, 0.0, 200.0]]), diameter_um=4.0)
samples = ((0.0, 2.0, 0.0), (0.0, 2.0, 200.0),
           (200.0, 2.0, 200.0), (-200.0, 2.0, 200.0))
# Bigger mesh: h_membrane 0.75 (vs 1.5) + h_outer 60 (vs 100). At
# ~5x the cell count of the standard Y-junction, this gives a serial
# baseline of several minutes — long enough that MPI overhead doesn't
# dominate.
scen = BranchedScenario(
    sections=[parent, ch1, ch2],
    Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
    e_leak_mV=-70.0, v_init_mV=-70.0,
    t_stop_ms=20.0, dt_ms=0.5,    # 40 timesteps to keep wall reasonable
    mechanism="passive",
    I_inj_nA=0.5, inj_position_um=(0.0,0.0,0.0), inj_radius_um=10.0,
    ecs_pad_um=1000.0,
    graded_h_membrane_um=0.75,
    graded_h_outer_um=60.0,
    graded_grade_distance_um=300.0,
    sample_positions_um=samples,
    outer_wall_bc="dirichlet",
    dirichlet_concentrations_at_wall=False,
)

if RANK == 0:
    tmp = tempfile.mkdtemp(prefix="mpi_scale_")
else:
    tmp = None
tmp = comm.bcast(tmp, root=0)

t_solve_start = time.time()
res = run_fem_branched(scen, work_dir=Path(tmp))
t_solve_end = time.time()
comm.Barrier()
t_total = time.time() - t0
v_at_inj = res.V_m_xt_V[0, -1] * 1e3
if RANK == 0:
    print(f"<<<RESULT n_ranks={SIZE} wall={t_total:.2f} solve={t_solve_end-t_solve_start:.2f} v_inj={v_at_inj:.4f}>>>", flush=True)
'''


def main():
    # Persist the worker as a temp file so each mpiexec launch can read it.
    worker_path = Path("/tmp/m4_mpi_scaling_worker.py")
    worker_path.write_text(WORKER)

    out_dir = Path("/tmp/m4_mpi_scaling")
    out_dir.mkdir(exist_ok=True)

    n_ranks_list = [1, 2, 4, 8]
    rows = []
    for n in n_ranks_list:
        log = out_dir / f"n{n}.log"
        cmd = [
            "conda", "run", "--no-capture-output", "-n", "fem_neuron-env",
            "mpiexec", "-n", str(n),
            "python", "-u", str(worker_path),
        ]
        print(f"\n=== mpiexec -n {n} ===", flush=True)
        t0 = time.time()
        with open(log, "w") as f:
            res = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        wall = time.time() - t0

        text = log.read_text()
        m = re.search(r"<<<RESULT (.+)>>>", text)
        if m and res.returncode == 0:
            kv = dict(s.split("=") for s in m.group(1).split())
            rows.append({
                "n": n,
                "wall_inner": float(kv["wall"]),
                "solve": float(kv["solve"]),
                "wall_outer": wall,
                "v_inj": float(kv["v_inj"]),
            })
            print(f"  n={n}: inner_wall={float(kv['wall']):.2f}s "
                  f"solve={float(kv['solve']):.2f}s "
                  f"V_m(parent(0))={float(kv['v_inj']):+.4f} mV", flush=True)
        else:
            print(f"  n={n} FAILED (exit {res.returncode}); see {log}", flush=True)
            rows.append({
                "n": n, "wall_inner": float("nan"), "solve": float("nan"),
                "wall_outer": wall, "v_inj": float("nan"),
            })

    print("\n=== Scaling summary ===")
    if rows and rows[0]["wall_inner"] == rows[0]["wall_inner"]:  # not NaN
        base = rows[0]["wall_inner"]
        base_solve = rows[0]["solve"]
    else:
        base = base_solve = float("nan")
    print(f"{'n':>3}  {'wall(s)':>8}  {'solve(s)':>9}  {'speedup_wall':>12}  {'speedup_solve':>13}  {'V_m':>10}")
    for r in rows:
        sw = base / r["wall_inner"] if r["wall_inner"] == r["wall_inner"] else float("nan")
        ss = base_solve / r["solve"] if r["solve"] == r["solve"] else float("nan")
        print(f"{r['n']:>3}  {r['wall_inner']:>8.2f}  {r['solve']:>9.2f}  "
              f"{sw:>12.2f}  {ss:>13.2f}  {r['v_inj']:>10.4f}")


if __name__ == "__main__":
    main()
