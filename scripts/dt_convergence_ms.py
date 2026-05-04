"""dt-convergence test on M&S j7 with eval-#007 params.

Hypothesis: post-AP ringing in FEM traces is operator-splitting error
between channel updates (cnexp) and PDE V_m solve (implicit Euler).
If true, smaller dt should reduce ringing. If ringing persists at
dt=0.005, the issue is structural (mesh / coupling) not just dt.

Test param set is run-5b eval #007 (V_peak=+63 mV, the closest
firing trace to NEURON's +57 we found):
    axon_gnabar_scale: 8.876
    axon_gkv_scale:    0.629
    axon_gpas_scale:   2.503
    axon_cm_scale:     1.508
    global_gnabar_scale: 3.038

Saves traces to comparisons/ms_j7/trace_dt{025,005}.npz, plus a
plot to docs/figs/ms_j7_dt_convergence.png.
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
}

DTS = [0.025, 0.005]


def run_at_dt(dt_ms: float) -> Path:
    p = dict(PARAMS_007)
    p["_dt_ms"] = dt_ms
    PARAM_FILE.write_text(json.dumps(p))
    print(f"\n=== dt={dt_ms} ms ===")
    t0 = time.time()
    cmd = ["conda", "run", "--no-capture-output", "-n", "fem_neuron-env",
           "python", "-u", "comparisons/runner.py", "ms_j7"]
    res = subprocess.run(cmd, cwd=str(PROJECT), text=True)
    if res.returncode != 0:
        raise RuntimeError(f"runner failed for dt={dt_ms}")
    elapsed = time.time() - t0
    print(f"  wall: {elapsed:.0f}s")
    out = TRACE_DIR / f"trace_fem_dt{int(round(dt_ms*1000)):03d}.npz"
    shutil.copy(TRACE_DIR / "trace_fem.npz", out)
    print(f"  saved: {out.name}")
    return out


def main() -> None:
    paths = []
    for dt in DTS:
        paths.append(run_at_dt(dt))

    print()
    print("=" * 60)
    print("dt-convergence runs complete:")
    for dt, p in zip(DTS, paths):
        print(f"  dt={dt:.4f} ms  →  {p.name}")
    print()
    print("Compare via:")
    print("  python scripts/plot_dt_convergence.py")


if __name__ == "__main__":
    main()
