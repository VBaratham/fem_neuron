"""M4.5 MPI smoke + scaling on M&S j7.

Validates that ``mpiexec -n N python ...`` works end-to-end on j7
(critical to confirm before committing a long MPI run, since the
HOC subprocess + mpi4py + dolfinx + cgx interaction is non-trivial —
see ``feedback_neuron_mpiexec_hang``: NEURON inside mpiexec hangs,
which we side-step via the HOC subprocess pattern).

Two modes:

  python -u m4_5_j7_mpi_smoke.py --smoke
      Runs n=1 and n=2 with tstop=0.025 (1 step) to verify the
      FEM solve doesn't deadlock on j7's per-section gamma_tags
      under MPI.

  python -u m4_5_j7_mpi_smoke.py --scale
      Sweeps n ∈ {1, 2, 4, 8} at tstop=2.5 (100 steps) to measure
      parallel speedup. Designed to fire AFTER the serial baseline
      finishes (pure compute, no useful output until end).

Each child run is launched via ``mpiexec -n <N>`` as a fresh
subprocess. The parent process orchestrates, doesn't itself use MPI.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path


WORKER = r'''
import os, sys, time, json, io
from pathlib import Path
ms_dir = Path("{ms_dir}"); os.chdir(ms_dir)
from mpi4py import MPI
RANK = MPI.COMM_WORLD.rank
SIZE = MPI.COMM_WORLD.size

from fem_neuron import h, config
config.reset()
config.mesh.primitive_shape = "polygonal_prism"
config.mesh.cross_section_n = 8
config.mesh.h_membrane_um = 3.0
config.mesh.simplify_pt3d_polyline = True
config.solver.direct_solver = True
config.solver.reassemble_lhs_every = 10

wrapper = ms_dir / "_mpi_wrapper.hoc"
if RANK == 0:
    wrapper.write_text("""
load_file("nrngui.hoc")
load_file("demofig1.hoc")
fig{fig}()
tstop = {tstop}
""")
MPI.COMM_WORLD.Barrier()

# Capture stdout so we can pluck out the cache HIT/STORE messages
# emitted by the branched mesher. Then forward everything to the real
# stdout afterward.
cache_buf = io.StringIO()
real_stdout = sys.stdout
class _Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, s):
        for st in self.streams: st.write(s)
    def flush(self):
        for st in self.streams:
            try: st.flush()
            except Exception: pass
sys.stdout = _Tee(real_stdout, cache_buf)

t0 = time.time()
try:
    t_load_0 = time.time()
    h.load_file(str(wrapper))
    t_load = time.time() - t_load_0

    t_run_0 = time.time()
    h.run()
    t_run = time.time() - t_run_0
    t_total = time.time() - t0

    # Inspect captured output for cache markers.
    cache_text = cache_buf.getvalue()
    cache_hit = "[branched mesh cache HIT]" in cache_text
    cache_store = "[branched mesh cache STORE]" in cache_text

    if RANK == 0:
        sys.stdout = real_stdout
        print(f"[mpi rank0] OK in {{t_total:.1f}}s ({{SIZE}} ranks) — "
              f"hoc/setup={{t_load:.1f}}s, run={{t_run:.1f}}s, "
              f"cache_hit={{cache_hit}}, cache_store={{cache_store}}",
              flush=True)
        print("[MPI_SMOKE_RESULT]", json.dumps({{
            "ok": True, "n_ranks": SIZE, "wall_s": t_total,
            "load_s": t_load, "run_s": t_run,
            "cache_hit": cache_hit, "cache_store": cache_store,
        }}))
    sys.exit(0)
except Exception as exc:
    t_total = time.time() - t0
    if RANK == 0:
        sys.stdout = real_stdout
        print(f"[mpi rank0] FAIL after {{t_total:.1f}}s: {{type(exc).__name__}}: {{exc}}",
              flush=True)
        import traceback
        traceback.print_exc()
        print("[MPI_SMOKE_RESULT]", json.dumps({{
            "ok": False, "n_ranks": SIZE, "wall_s": t_total,
            "error": f"{{type(exc).__name__}}: {{exc}}"
        }}))
    sys.exit(1)
'''


def run_one(n_ranks: int, ms_dir: Path, tstop: float, timeout_s: int,
            fig: str = "1b") -> dict:
    print(f"\n{'='*70}\nrun: n_ranks={n_ranks}, fig={fig}, tstop={tstop} ms\n{'='*70}",
          flush=True)
    code = WORKER.format(ms_dir=str(ms_dir), tstop=tstop, fig=fig)
    t0 = time.time()
    cmd = ["mpiexec", "-n", str(n_ranks), sys.executable, "-u", "-c", code]
    # Pin OpenMP/MKL/OpenBLAS thread counts to 1 per rank. Without this,
    # PETSc/MUMPS/numpy each spawn their own thread pools per rank and
    # mpiexec n>1 oversubscribes the machine — measured anti-scaling
    # (n=2 slower than n=1, n=4 slower still) on j7 without these.
    env = os.environ.copy()
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[var] = "1"
    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout_s, env=env,
    )
    elapsed = time.time() - t0
    payload = None
    for line in result.stdout.splitlines():
        if line.startswith("[MPI_SMOKE_RESULT]"):
            import json
            payload = json.loads(line.split(" ", 1)[1])
            break
    print(f"[n={n_ranks}] returncode={result.returncode} wall={elapsed:.1f}s",
          flush=True)
    if not payload:
        print(f"  stdout tail:\n{result.stdout[-1500:]}")
        print(f"  stderr tail:\n{result.stderr[-1500:]}")
    return {
        "n_ranks": n_ranks,
        "wall_s": elapsed,
        "payload": payload,
        "rc": result.returncode,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ms-dir", type=Path, default=Path("/tmp/ms_2488/cells"))
    p.add_argument("--smoke", action="store_true",
                   help="Quick n=1/2 smoke (tstop=0.025).")
    p.add_argument("--scale", action="store_true",
                   help="Full n=1/2/4/8 scaling sweep (tstop=2.5).")
    p.add_argument("--timeout", type=int, default=3600,
                   help="Per-run timeout in seconds.")
    p.add_argument("--fig", default="1b", choices=["1a", "1b", "1c", "1d"],
                   help="M&S panel: 1a=lcAS3 (1 sec), 1b=j7 (default), "
                        "1c=j8 (biggest), 1d=j4a.")
    args = p.parse_args()

    if not (args.smoke or args.scale):
        print("error: need --smoke or --scale", file=sys.stderr)
        return 2

    ms_dir = args.ms_dir.resolve()
    if not (ms_dir / "demofig1.hoc").is_file():
        print(f"error: {ms_dir}/demofig1.hoc not found", file=sys.stderr)
        return 2

    if args.smoke:
        rounds = [(1, 0.025), (2, 0.025)]
    else:
        rounds = [(1, 2.5), (2, 2.5), (4, 2.5), (8, 2.5)]

    rows = []
    for n, tstop in rounds:
        rows.append(run_one(n, ms_dir, tstop, args.timeout, fig=args.fig))

    print(f"\n{'='*70}\nSUMMARY\n{'='*70}")
    print(f"{'n_ranks':>8} {'total':>9} {'load':>8} {'run':>8} "
          f"{'cache':>8} {'speedup(run)':>14}")
    base_run = next(
        (r["payload"]["run_s"] for r in rows
         if r["n_ranks"] == 1 and r["payload"] and r["payload"]["ok"]),
        None,
    )
    for r in rows:
        p_ = r["payload"]
        if p_ and p_["ok"]:
            speedup = (base_run / p_["run_s"]) if base_run else float("nan")
            cache = "HIT" if p_.get("cache_hit") else (
                "STORE" if p_.get("cache_store") else "?"
            )
            print(f"{r['n_ranks']:>8} {p_['wall_s']:>9.1f} {p_.get('load_s', 0):>8.1f} "
                  f"{p_.get('run_s', 0):>8.1f} {cache:>8} {speedup:>13.2f}×")
        else:
            err = (p_.get("error") if p_ else None) or "(no result)"
            print(f"{r['n_ranks']:>8} {r['wall_s']:>9.1f}   FAIL: {err[:40]}")


if __name__ == "__main__":
    raise SystemExit(main())
