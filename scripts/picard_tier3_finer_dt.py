"""Tier 3: vanilla M&S + dt=0.01 + Picard=3.

Tier 1 (vanilla, dt=0.025) and Tier 2 (×2 gNa, dt=0.025) both fail
to escape into a sharp AP — they monotonically depolarize and
plateau without firing. This identifies dt=0.025 implicit-Euler
damping as the bottleneck rather than parameter strength.

Tier 3 tests whether 2.5x finer dt (0.01) recovers the sharp AP
rise that NEURON's Crank-Nicolson + cnexp gets at dt=0.025.

Cost: 500 steps × ~50s/step = ~7 hr.
"""
from __future__ import annotations
import json, os, shutil, subprocess, time
from pathlib import Path

PROJECT = Path("/Users/vbaratham/claude/fem_neuron")
TRACE_DIR = PROJECT / "comparisons/ms_j7"
PARAM_FILE = Path("/tmp/ms_fit_params.json")

PARAMS_TIER3 = {
    "axon_gnabar_scale":    1.0,
    "axon_gkv_scale":       1.0,
    "axon_gpas_scale":      1.0,
    "axon_cm_scale":        1.0,
    "global_gnabar_scale":  1.0,
    "_fast_mode":           True,
    "_dt_ms":               0.01,
    "_picard_max_iters":    3,
}


def main() -> None:
    PARAM_FILE.write_text(json.dumps(PARAMS_TIER3))
    print("Tier 3: vanilla scales + dt=0.01 + Picard=3 (500 steps)")
    t0 = time.time()
    env = os.environ.copy()
    env["FEM_NEURON_PARTIAL_TRACE_PATH"] = str(
        TRACE_DIR / "trace_fem_partial.npz"
    )
    cmd = ["conda", "run", "--no-capture-output", "-n", "fem_neuron-env",
           "python", "-u", "comparisons/runner.py", "ms_j7"]
    res = subprocess.run(cmd, cwd=str(PROJECT), text=True, env=env)
    if res.returncode != 0:
        raise RuntimeError("runner failed")
    elapsed = time.time() - t0
    print(f"\nWall: {elapsed:.0f}s")

    out = TRACE_DIR / "trace_fem_picard_tier3_dt01.npz"
    shutil.copy(TRACE_DIR / "trace_fem.npz", out)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
