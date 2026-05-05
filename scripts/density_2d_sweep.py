"""2D sweep over absolute (gbar_na, gbar_kv) at iseg on M&S j7.

Earlier sweeps used "scale × M&S vanilla" multipliers, so all
configurations stayed at gbar_na ≥ 30000 — past the FEM scheme's
stability ceiling (verified by the single-cylinder runaway test on
2026-05-03). This sweep explores the regime BELOW vanilla density
where the implicit-Euler+cnexp+Picard scheme can plausibly produce
clean APs.

Search grid (24 points):
  gbar_na ∈ {500, 1000, 2000, 5000, 10000, 20000}  pS/µm²
  gbar_kv ∈ {200, 500, 1000, 2000}                  pS/µm²

Other params kept at vanilla (axon_gpas_scale=1, axon_cm_scale=1,
global_gnabar_scale=1 — soma/dendrite/node densities untouched).

Each eval takes ~28 min; full grid ~11 hr. Scoring on V_peak,
V_min after AP, and trace smoothness — tabulated at the end.
"""
from __future__ import annotations
import json, os, shutil, subprocess, time
from itertools import product
from pathlib import Path
import numpy as np

PROJECT = Path("/Users/vbaratham/claude/fem_neuron")
TRACE_DIR = PROJECT / "comparisons/ms_j7"
PARAM_FILE = Path("/tmp/ms_fit_params.json")
OUT_DIR = TRACE_DIR / "density_2d_sweep"
OUT_DIR.mkdir(exist_ok=True)

GBAR_NA_GRID = (1000, 2000, 5000, 10000, 20000)
GBAR_KV_GRID = (200, 500, 1000, 2000)

VANILLA_NA = 30000.0  # M&S iseg na.mod gbar
VANILLA_KV = 2000.0   # M&S iseg kv.mod gbar


def run_point(gbar_na: float, gbar_kv: float) -> tuple[str, dict]:
    name = f"na{int(gbar_na)}_kv{int(gbar_kv)}"
    params = {
        "axon_gnabar_scale":   gbar_na / VANILLA_NA,
        "axon_gkv_scale":      gbar_kv / VANILLA_KV,
        "axon_gpas_scale":     1.0,
        "axon_cm_scale":       1.0,
        "global_gnabar_scale": 1.0,
        "_fast_mode":          True,
        "_dt_ms":              0.025,
        "_tstop_ms":           5.0,
        # picard=0 (legacy single-pass): we're mapping the firing boundary,
        # not refining trace shape. Operator-splitting ringing at lower
        # densities is mild and doesn't change the fire-vs-no-fire
        # categorical answer. Promising points can be re-run with
        # picard=3 for clean post-AP shape.
        "_picard_max_iters":   0,
    }
    PARAM_FILE.write_text(json.dumps(params))
    print(f"\n{'='*60}\n{name}: gbar_na={gbar_na} gbar_kv={gbar_kv}\n{'='*60}",
          flush=True)
    t0 = time.time()
    env = os.environ.copy()
    env["FEM_NEURON_PARTIAL_TRACE_PATH"] = str(
        OUT_DIR / f"trace_partial_{name}.npz"
    )
    cmd = ["conda", "run", "--no-capture-output", "-n", "fem_neuron-env",
           "python", "-u", "comparisons/runner.py", "ms_j7"]
    res = subprocess.run(cmd, cwd=str(PROJECT), text=True, env=env)
    elapsed = time.time() - t0
    if res.returncode != 0:
        print(f"!!! {name} FAILED (exit {res.returncode}) after {elapsed:.0f}s",
              flush=True)
        return name, {"failed": True, "wall_s": elapsed}
    print(f"{name} wall: {elapsed:.0f}s", flush=True)
    out = OUT_DIR / f"trace_{name}.npz"
    shutil.copy(TRACE_DIR / "trace_fem.npz", out)
    print(f"  saved: {out.name}", flush=True)
    f = np.load(out)
    v = f["v_mV"]
    diag = {
        "v_peak":    float(v.max()),
        "v_min":     float(v.min()),
        "v_end":     float(v[-1]),
        "smoothness": float(np.std(np.diff(v, n=2))),
        "wall_s":    elapsed,
    }
    print(f"  V_peak={diag['v_peak']:+7.2f}  V_min={diag['v_min']:+7.2f}  "
          f"V_end={diag['v_end']:+7.2f}  smooth={diag['smoothness']:5.2f}",
          flush=True)
    return name, diag


def main() -> None:
    grid = list(product(GBAR_NA_GRID, GBAR_KV_GRID))
    print(f"Density 2D sweep — {len(grid)} points, ~{len(grid) * 28} min total",
          flush=True)
    summary: dict = {}
    sweep_t0 = time.time()
    for i, (gna, gkv) in enumerate(grid, 1):
        print(f"\n--- point {i}/{len(grid)} ---", flush=True)
        name, diag = run_point(gna, gkv)
        summary[name] = {"gbar_na": gna, "gbar_kv": gkv, **diag}
        # Persist after every eval so partial results survive a crash.
        (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

    # Final report
    elapsed = time.time() - sweep_t0
    print(f"\nTotal sweep wall: {elapsed:.0f}s = {elapsed/3600:.1f} hr")
    print(f"\n{'name':<24} {'V_peak':>8} {'V_min':>8} {'V_end':>8} {'smooth':>8}")
    for name, d in summary.items():
        if d.get("failed"):
            print(f"{name:<24}  FAILED")
        else:
            print(f"{name:<24} {d['v_peak']:+8.2f} {d['v_min']:+8.2f} "
                  f"{d['v_end']:+8.2f} {d['smoothness']:8.2f}")


if __name__ == "__main__":
    main()
