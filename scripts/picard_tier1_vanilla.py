"""Tier 1 of the intelligent-params plan: vanilla M&S + σ=0.53 + Picard=3.

Hypothesis: BO never tried vanilla scales because we hadn't yet
diagnosed operator-splitting. Now that Picard fixes that and σ-tuning
fixes cable coupling, vanilla M&S params may produce a NEURON-like AP
at native dt=0.025.

Sets _fast_mode=True (h_membrane=1.5, tstop=5 ms — matches NEURON
target trace). Writes partial trace to comparisons/ms_j7/trace_fem_partial.npz
every 10 steps so the run can be inspected mid-simulation.
"""
from __future__ import annotations
import json, os, shutil, subprocess, time
from pathlib import Path

PROJECT = Path("/Users/vbaratham/claude/fem_neuron")
TRACE_DIR = PROJECT / "comparisons/ms_j7"
PARAM_FILE = Path("/tmp/ms_fit_params.json")

PARAMS_VANILLA = {
    "axon_gnabar_scale":    1.0,
    "axon_gkv_scale":       1.0,
    "axon_gpas_scale":      1.0,
    "axon_cm_scale":        1.0,
    "global_gnabar_scale":  1.0,
    "_fast_mode":           True,
    "_dt_ms":               0.025,
    "_picard_max_iters":    3,
}


def main() -> None:
    PARAM_FILE.write_text(json.dumps(PARAMS_VANILLA))
    print("Tier 1: vanilla M&S scales + σ=0.53 + Picard=3 + dt=0.025")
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

    out = TRACE_DIR / "trace_fem_picard_vanilla.npz"
    shutil.copy(TRACE_DIR / "trace_fem.npz", out)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
