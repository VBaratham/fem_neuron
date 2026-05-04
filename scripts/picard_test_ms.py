"""Picard-iteration test on M&S j7 with eval-#007 params.

Runs the same params that produced the ringing trace in the dt-convergence
study, but with Picard fixed-point coupling between PDE solve and gate
update. Hypothesis: post-AP ringing was caused by 1-step lag between
gate update (V_n rates) and PDE solve (V_{n+1}); Picard iteration
removes the lag and gives a clean trace at the native dt=0.025.

Test param set (run-5b eval #007 — V_peak=+63 baseline, +160 at dt=0.005):
    axon_gnabar_scale: 8.876
    axon_gkv_scale:    0.629
    axon_gpas_scale:   2.503
    axon_cm_scale:     1.508
    global_gnabar_scale: 3.038

Compares dt=0.025 + Picard iterations vs the existing
trace_fem_dt025.npz (no Picard) and trace_fem_dt005.npz (5x finer dt).
"""
from __future__ import annotations
import json, shutil, subprocess, time
from pathlib import Path

PROJECT = Path("/Users/vbaratham/claude/fem_neuron")
TRACE_DIR = PROJECT / "comparisons/ms_j7"
PARAM_FILE = Path("/tmp/ms_fit_params.json")

PARAMS_007 = {
    "axon_gnabar_scale":    8.875897057031326,
    "axon_gkv_scale":       0.6289568282577029,
    "axon_gpas_scale":      2.503453720861497,
    "axon_cm_scale":        1.5075229817452538,
    "global_gnabar_scale":  3.037525673757492,
    "_fast_mode":           True,
    "_dt_ms":               0.025,
    "_picard_max_iters":    3,
}


def main() -> None:
    import os
    PARAM_FILE.write_text(json.dumps(PARAMS_007))
    print("Running M&S j7 at dt=0.025 with picard_max_iters=3 ...")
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

    # Save aside as trace_fem_picard.npz to compare with no-Picard runs.
    out = TRACE_DIR / "trace_fem_picard.npz"
    shutil.copy(TRACE_DIR / "trace_fem.npz", out)
    print(f"Saved: {out}")
    print()
    print("Compare with:")
    print("  no Picard, dt=0.025: trace_fem_dt025.npz")
    print("  no Picard, dt=0.005: trace_fem_dt005.npz")
    print("  Picard,    dt=0.025: trace_fem_picard.npz")


if __name__ == "__main__":
    main()
