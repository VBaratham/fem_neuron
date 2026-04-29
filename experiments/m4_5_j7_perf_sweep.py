"""M4.5 perf sweep on M&S j7 — to run after the serial 50ms baseline.

Sweeps several perf knobs over a SHORT j7 simulation (tstop=1 ms,
40 steps) so each run completes in a manageable wall clock. Compares
total wall, per-step assemble cost, and final V_m at soma(0.5).

Knobs swept:
  baseline:              everything default
  lhs_stride_5:          config.solver.reassemble_lhs_every = 5
  lhs_stride_10:         config.solver.reassemble_lhs_every = 10
  warm_start_off:        config.solver.ksp_nonzero_initial_guess = False
  reuse_lhs_forever:     config.solver.reuse_lhs_matrix = True

Each run is a fresh subprocess (own gmsh state, own FEM problem)
launched from this script. Output is a comparison table.

Usage::

    cd /tmp/ms_2488/cells
    python -u <repo>/examples/m4_5_j7_perf_sweep.py
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path


WORKER = r'''
import os, sys, time, traceback, json
from pathlib import Path
ms_dir = Path("{ms_dir}"); os.chdir(ms_dir)

from fem_neuron import h, config
config.reset()
# M4.6 mesh switches that make j7 mesh
config.mesh.primitive_shape = "polygonal_prism"
config.mesh.cross_section_n = 8
config.mesh.h_membrane_um = 3.0
config.mesh.simplify_pt3d_polyline = True
# Knob under test
{knob_code}

wrapper = ms_dir / "_perf_wrapper.hoc"
wrapper.write_text("""
load_file("nrngui.hoc")
load_file("demofig1.hoc")
fig1b()
tstop = {tstop}
""")

t0 = time.time()
h.load_file(str(wrapper))
soma = next((s for s in h._sections if s.name == "soma"), h._sections[0])
v_vec = h.Vector().record(soma(0.5)._ref_v)
t_vec = h.Vector().record(h._ref_t)
t_load = time.time() - t0

t1 = time.time()
try:
    h.run()
    t_run = time.time() - t1
    import numpy as np
    v = np.asarray(v_vec.to_python())
    t = np.asarray(t_vec.to_python())
    out = {{
        "ok": True,
        "load_s": t_load,
        "run_s": t_run,
        "v_final_mV": float(v[-1]) if len(v) else None,
        "v_min_mV": float(v.min()) if len(v) else None,
        "v_max_mV": float(v.max()) if len(v) else None,
    }}
except Exception as exc:
    t_run = time.time() - t1
    out = {{
        "ok": False,
        "error": f"{{type(exc).__name__}}: {{exc}}",
        "load_s": t_load,
        "run_s": t_run,
    }}
print("[PERF_SWEEP_RESULT]", json.dumps(out))
sys.exit(0 if out["ok"] else 1)
'''


def _knob_code(knobs: dict) -> str:
    """Translate a dict of (config-path, value) pairs into Python lines."""
    lines = []
    for path, value in knobs.items():
        # path = "solver.reassemble_lhs_every", value = 5
        group, attr = path.split(".")
        lines.append(f"setattr(config.{group}, {attr!r}, {value!r})")
    return "; ".join(lines) or "pass"


def run_one(label: str, knobs: dict, ms_dir: Path, tstop: float) -> dict:
    print(f"\n{'='*70}\nrun: {label}\n  knobs: {knobs}\n{'='*70}", flush=True)
    code = WORKER.format(
        ms_dir=str(ms_dir),
        knob_code=_knob_code(knobs),
        tstop=tstop,
    )
    t0 = time.time()
    result = subprocess.run(
        [sys.executable, "-u", "-c", code],
        capture_output=True, text=True, timeout=3600,
    )
    elapsed = time.time() - t0
    payload = None
    for line in result.stdout.splitlines():
        if line.startswith("[PERF_SWEEP_RESULT]"):
            import json
            payload = json.loads(line.split(" ", 1)[1])
            break
    print(f"[{label}] returncode={result.returncode} wall={elapsed:.1f}s", flush=True)
    if payload:
        print(f"  load={payload['load_s']:.1f}s, run={payload['run_s']:.1f}s, "
              f"v_final={payload.get('v_final_mV')!r} mV", flush=True)
    else:
        # Print last 30 lines of stderr to help diagnose
        print(f"  no [PERF_SWEEP_RESULT] line. stderr tail:")
        print("\n".join(result.stderr.splitlines()[-30:]))
    return {"label": label, "knobs": knobs, "wall_s": elapsed, "payload": payload}


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--ms-dir", type=Path, default=Path("/tmp/ms_2488/cells"))
    p.add_argument("--tstop", type=float, default=1.0,
                   help="Sim time in ms (default 1.0 = 40 steps).")
    args = p.parse_args()

    runs = [
        ("baseline",          {}),
        ("lhs_stride_2",      {"solver.reassemble_lhs_every": 2}),
        ("lhs_stride_5",      {"solver.reassemble_lhs_every": 5}),
        ("lhs_stride_10",     {"solver.reassemble_lhs_every": 10}),
        ("reuse_lhs_forever", {"solver.reuse_lhs_matrix": True}),
        ("warm_start_off",    {"solver.ksp_nonzero_initial_guess": False}),
    ]

    rows = []
    for label, knobs in runs:
        rows.append(run_one(label, knobs, args.ms_dir.resolve(), args.tstop))

    print(f"\n{'='*70}\nSUMMARY\n{'='*70}")
    print(f"{'label':<22} {'wall(s)':>10} {'load(s)':>9} {'run(s)':>9} "
          f"{'v_final mV':>11} {'speedup vs baseline'}")
    base_run_s = next(
        (r["payload"]["run_s"] for r in rows
         if r["label"] == "baseline" and r["payload"] and r["payload"]["ok"]),
        None,
    )
    for r in rows:
        p_ = r["payload"]
        if p_ and p_["ok"]:
            speedup = (base_run_s / p_["run_s"]) if base_run_s else float("nan")
            print(f"{r['label']:<22} {r['wall_s']:>10.1f} "
                  f"{p_['load_s']:>9.1f} {p_['run_s']:>9.1f} "
                  f"{p_.get('v_final_mV', float('nan')):>11.3f} "
                  f"{speedup:>15.2f}×")
        else:
            err = p_.get("error", "?") if p_ else "no payload"
            print(f"{r['label']:<22} {r['wall_s']:>10.1f}   FAIL: {err[:40]}")


if __name__ == "__main__":
    raise SystemExit(main())
