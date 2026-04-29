"""LHS-stride calibration with direct solver on M&S j7 (or smaller cell).

Calibration findings (2026-04-28, M&S j7, tstop=2ms, direct solver):

  stride  wall(s)  run(s)   V_m final     ΔV_m vs N=1   speedup
       1   1263    1262.3   -70.0205      +0.0000        1.00×
       5    666     665.3   -70.0205      +0.0000        1.90×
      10    591     590.3   -70.0205      -0.0000        2.14×
      20    552     551.0   -70.0205      -0.0000        2.29×
      50    537     536.0   -70.0205      +0.0000        2.35×

V_m identical across all strides. Speedup plateaus around 2.3×;
factorization cost floor is the back-substitution + RHS-only assembly.
Stride=10 is a conservative pick (2.14× speedup, still tight LHS).

Note: this calibration's tstop=2ms with M&S delay=5ms means IClamp
never turned on during the run — it's pure timing comparison (LHS
reuse with no source change). Real-world V_m drift from stride
will need to be re-validated when IClamp is active and concentrations
evolve from channel currents.


Direct solver (MUMPS) refactors the LHS matrix every step by default
(``reassemble_lhs_every=1``), which is the dominant per-step cost on
real cells (~14-15 s/step on j7). Setting ``reassemble_lhs_every=N``
reuses the factorization for N-1 RHS-only solves between refactors.
The factorization is shared, so each "reused" step costs only the
back-substitution + RHS reassembly — a fraction of full direct cost.

This script sweeps several stride values and reports:
  - total wall time (the main thing we're optimizing)
  - per-step breakdown (assemble vs ksp_solve)
  - final V_m at soma(0.5)
  - V_m drift vs N=1 baseline (the accuracy cost of reusing stale LHS)

Trade-off: larger N saves time but uses an older LHS that doesn't
reflect current concentrations / σ_k via Nernst-Einstein. For
electrically passive scenarios on short timescales the LHS barely
moves and N can be large. For active channels on long runs the LHS
evolves more.

Usage::

    cd /tmp/ms_2488/cells   # or wherever the M&S setup lives
    python -u <repo>/examples/m5_lhs_stride_direct_calibration.py [--strides 1,5,10,20,50] [--tstop 2.0]

Output: a small comparison table. Pick the largest N where V_m drift
vs N=1 is within your tolerance (e.g. 1% relative or 0.1 mV absolute).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


WORKER = r'''
import os, sys, time, json
from pathlib import Path
import numpy as np
ms_dir = Path("{ms_dir}"); os.chdir(ms_dir)
from fem_neuron import h, config
config.reset()
config.mesh.primitive_shape = "polygonal_prism"
config.mesh.cross_section_n = 8
config.mesh.h_membrane_um = 3.0
config.mesh.simplify_pt3d_polyline = True
config.solver.direct_solver = True
config.solver.reassemble_lhs_every = {stride}
config.solver.iclamp_method = "neumann"

wrapper = ms_dir / "_lhs_stride_wrapper.hoc"
wrapper.write_text("""
load_file(\"nrngui.hoc\")
load_file(\"demofig1.hoc\")
fig1b()
tstop = {tstop}
""")
t0 = time.time()
h.load_file(str(wrapper))
soma = next((s for s in h._sections if s.name == "soma"), h._sections[0])
v_vec = h.Vector().record(soma(0.5)._ref_v)
t_vec = h.Vector().record(h._ref_t)
t_setup = time.time() - t0
print(f"setup: {{t_setup:.1f}}s", flush=True)

t1 = time.time()
h.run()
t_run = time.time() - t1
v = np.asarray(v_vec.to_python())
t = np.asarray(t_vec.to_python())
out = {{
    "stride": {stride},
    "tstop_ms": {tstop},
    "n_steps": len(v) - 1 if len(v) > 0 else 0,
    "t_setup_s": float(t_setup),
    "t_run_s": float(t_run),
    "v_init_mV": float(v[0]) if len(v) else None,
    "v_final_mV": float(v[-1]) if len(v) else None,
    "v_min_mV": float(v.min()) if len(v) else None,
    "v_max_mV": float(v.max()) if len(v) else None,
}}
print("[STRIDE_RESULT]", json.dumps(out), flush=True)
'''


def run_one(stride: int, ms_dir: Path, tstop: float) -> dict:
    print(f"\n{'='*72}\nstride={stride}, tstop={tstop} ms\n{'='*72}", flush=True)
    code = WORKER.format(ms_dir=str(ms_dir), stride=stride, tstop=tstop)
    t0 = time.time()
    result = subprocess.run(
        [sys.executable, "-u", "-c", code],
        capture_output=True, text=True, timeout=14400,  # 4 hr cap
    )
    elapsed = time.time() - t0
    payload = None
    for line in result.stdout.splitlines():
        if line.startswith("[STRIDE_RESULT]"):
            payload = json.loads(line.split(" ", 1)[1])
            break
    print(f"\n[stride={stride}] returncode={result.returncode}, wall={elapsed:.1f}s", flush=True)
    if not payload:
        print("  no result payload. stderr tail:", flush=True)
        print("\n".join(result.stderr.splitlines()[-30:]), flush=True)
    else:
        print(f"  setup={payload['t_setup_s']:.1f}s, run={payload['t_run_s']:.1f}s, "
              f"V_m final={payload['v_final_mV']:.4f} mV", flush=True)
    return {"stride": stride, "wall_s": elapsed, "rc": result.returncode, "payload": payload}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ms-dir", type=Path, default=Path("/tmp/ms_2488/cells"))
    p.add_argument("--strides", type=str, default="1,5,10,20,50",
                   help="Comma-separated stride values")
    p.add_argument("--tstop", type=float, default=2.0,
                   help="Sim time in ms per trial (default 2 = 80 steps; "
                        "long enough to amortize startup but short enough "
                        "to compare 5 trials in reasonable time)")
    args = p.parse_args()

    ms_dir = args.ms_dir.resolve()
    if not (ms_dir / "demofig1.hoc").is_file():
        print(f"error: {ms_dir}/demofig1.hoc not found", file=sys.stderr)
        return 2

    strides = [int(s) for s in args.strides.split(",") if s.strip()]
    rows = []
    for n in strides:
        rows.append(run_one(n, ms_dir, args.tstop))

    print(f"\n{'='*72}\nSUMMARY (tstop={args.tstop} ms)\n{'='*72}")
    print(f"{'stride':>6}  {'wall(s)':>10}  {'run(s)':>9}  "
          f"{'V_m final':>12}  {'ΔV_m vs N=1 (mV)':>18}  {'speedup':>9}")
    base_run = next(
        (r["payload"]["t_run_s"] for r in rows
         if r["stride"] == 1 and r["payload"]),
        None,
    )
    base_v = next(
        (r["payload"]["v_final_mV"] for r in rows
         if r["stride"] == 1 and r["payload"]),
        None,
    )
    for r in rows:
        p_ = r["payload"]
        if not p_:
            print(f"{r['stride']:>6}  {r['wall_s']:>10.1f}  FAIL")
            continue
        speedup = (base_run / p_["t_run_s"]) if base_run else float("nan")
        dv = (p_["v_final_mV"] - base_v) if base_v is not None else float("nan")
        print(f"{r['stride']:>6}  {r['wall_s']:>10.1f}  {p_['t_run_s']:>9.1f}  "
              f"{p_['v_final_mV']:>12.4f}  {dv:>+18.4f}  {speedup:>8.2f}×")

    print(f"\nPick the largest stride where ΔV_m is within tolerance.")
    print(f"For j7-class cells, |ΔV_m| < 0.5 mV is usually fine for V_m validation.")


if __name__ == "__main__":
    raise SystemExit(main())
