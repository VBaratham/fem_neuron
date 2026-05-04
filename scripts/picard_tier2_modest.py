"""Tier 2 of intelligent-params plan: modest scale-up.

Tier 1 (vanilla) failed because implicit-Euler at dt=0.025 dissipates
the AP rise too much; cell depolarizes monotonically but doesn't
escape into a spike within 5 ms.

Tier 2 compensates with a 2-3x gNa boost to overpower the
discretization damping. Compared to BO's #007 (gNa scaled 27x at
iseg via 8.876 * 3.038 = ×27): we use 2x at iseg, 1.5x globally
(=×3 at iseg). Much more biophysically reasonable.

Other params:
- gKv = 1.0 (baseline) — let K activate naturally for repolarization
- gpas = 1.5 (modest leak boost) — damp ringing, don't kill firing
- cm = 1.0 (baseline)
"""
from __future__ import annotations
import json, os, shutil, subprocess, time
from pathlib import Path

PROJECT = Path("/Users/vbaratham/claude/fem_neuron")
TRACE_DIR = PROJECT / "comparisons/ms_j7"
PARAM_FILE = Path("/tmp/ms_fit_params.json")

PARAMS_TIER2 = {
    "axon_gnabar_scale":    2.0,
    "axon_gkv_scale":       1.0,
    "axon_gpas_scale":      1.5,
    "axon_cm_scale":        1.0,
    "global_gnabar_scale":  1.5,
    "_fast_mode":           True,
    "_dt_ms":               0.025,
    "_picard_max_iters":    3,
}


def main() -> None:
    PARAM_FILE.write_text(json.dumps(PARAMS_TIER2))
    print("Tier 2: modest scale-up (gNa×2 + global×1.5) + Picard=3 + dt=0.025")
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

    out = TRACE_DIR / "trace_fem_picard_tier2.npz"
    shutil.copy(TRACE_DIR / "trace_fem.npz", out)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
