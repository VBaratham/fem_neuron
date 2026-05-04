"""Tuning sweep: starting from Tier 5's confirmed-firing config
(gNa×5 + global×2 + gKv×0.1 + Picard=3, dt=0.025), vary K to
recover AHP / clean repolarization.

Tier 5 result was: AP fires (peak +4), but plateaus at -10 mV with
no AHP — gKv×0.1 leaves K too weak for repolarization.

  Tier 5b: gNa×5 + global×2 + gKv×0.5 + dt=0.025
           → modest K boost; does AHP form?
  Tier 5c: gNa×5 + global×2 + gKv×1.0 + dt=0.025
           → vanilla K; does AP still fire? Does AHP form?
  Tier 5d: gNa×5 + global×2 + gKv×1.0 + dt=0.01
           → vanilla K + finer dt; cleanest target.

Total ~ 3 + 3 + 8 = ~14 hr.

Outputs each tier's trace as comparisons/ms_j7/trace_fem_picard_5N.npz.
"""
from __future__ import annotations
import json, os, shutil, subprocess, time
from pathlib import Path

PROJECT = Path("/Users/vbaratham/claude/fem_neuron")
TRACE_DIR = PROJECT / "comparisons/ms_j7"
PARAM_FILE = Path("/tmp/ms_fit_params.json")

BASE = {
    "axon_gnabar_scale":    5.0,
    "axon_gpas_scale":      1.0,
    "axon_cm_scale":        1.0,
    "global_gnabar_scale":  2.0,
    "_fast_mode":           True,
    "_tstop_ms":            5.0,
    "_picard_max_iters":    3,
}

TIERS = [
    ("tier5b_K05", {**BASE, "axon_gkv_scale": 0.5, "_dt_ms": 0.025}),
    ("tier5c_K10", {**BASE, "axon_gkv_scale": 1.0, "_dt_ms": 0.025}),
    ("tier5d_K10_dt01", {**BASE, "axon_gkv_scale": 1.0, "_dt_ms": 0.01}),
]


def run_tier(name: str, params: dict) -> None:
    PARAM_FILE.write_text(json.dumps(params))
    print(f"\n{'='*60}\nTier {name}\n{'='*60}", flush=True)
    print(f"params: {params}", flush=True)
    t0 = time.time()
    env = os.environ.copy()
    env["FEM_NEURON_PARTIAL_TRACE_PATH"] = str(
        TRACE_DIR / f"trace_fem_partial_{name}.npz"
    )
    cmd = ["conda", "run", "--no-capture-output", "-n", "fem_neuron-env",
           "python", "-u", "comparisons/runner.py", "ms_j7"]
    res = subprocess.run(cmd, cwd=str(PROJECT), text=True, env=env)
    elapsed = time.time() - t0
    if res.returncode != 0:
        print(f"!!! {name} FAILED (exit {res.returncode}) after {elapsed:.0f}s",
              flush=True)
        return
    print(f"\n{name} wall: {elapsed:.0f}s", flush=True)
    out = TRACE_DIR / f"trace_fem_picard_{name}.npz"
    shutil.copy(TRACE_DIR / "trace_fem.npz", out)
    print(f"saved: {out}", flush=True)


def main() -> None:
    print(f"Tuning sweep — {len(TIERS)} tiers, ~14 hr total", flush=True)
    sweep_t0 = time.time()
    for name, params in TIERS:
        run_tier(name, params)
    print(f"\nSweep total wall: {(time.time() - sweep_t0):.0f}s")


if __name__ == "__main__":
    main()
