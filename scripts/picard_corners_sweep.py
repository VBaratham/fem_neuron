"""Param-space corner sweep: rule out remaining 'maybe we missed it'
parameter combos before committing to structural CN/implicit-gate
fix.

Five corner probes, sequential:

  Tier 4: vanilla + gKv×0.1 + dt=0.025 + 5ms
          → does removing K opposition unlock Na escape?
  Tier 5: gNa×5 (axon) + gKv×0.1 + dt=0.025 + 5ms
          → max offense + min defense; if this fails, params won't help.
  Tier 6: vanilla + dt=0.005 + 5ms
          → is dt resolution alone enough at vanilla scales?
  Tier 7: vanilla + iseg-stim + dt=0.025 + 5ms
          → bypass cable propagation; tests if AP can fire when fed
            current directly into the AP-initiation zone.
  Tier 8: vanilla + tstop=20ms + dt=0.025
          → maybe firing happens late, beyond our 5ms window.

Total wall: ~3 + 3 + 12 + 3 + 12 = ~33 hours.

Outputs each tier's trace as comparisons/ms_j7/trace_fem_picard_tierN.npz.
"""
from __future__ import annotations
import json, os, shutil, subprocess, time
from pathlib import Path

PROJECT = Path("/Users/vbaratham/claude/fem_neuron")
TRACE_DIR = PROJECT / "comparisons/ms_j7"
PARAM_FILE = Path("/tmp/ms_fit_params.json")

TIERS = [
    ("tier4_lowK", {
        "axon_gnabar_scale":   1.0,
        "axon_gkv_scale":      0.1,
        "axon_gpas_scale":     1.0,
        "axon_cm_scale":       1.0,
        "global_gnabar_scale": 1.0,
        "_fast_mode":          True,
        "_dt_ms":              0.025,
        "_tstop_ms":           5.0,
        "_picard_max_iters":   3,
    }),
    ("tier5_extreme", {
        "axon_gnabar_scale":   5.0,
        "axon_gkv_scale":      0.1,
        "axon_gpas_scale":     1.0,
        "axon_cm_scale":       1.0,
        "global_gnabar_scale": 2.0,
        "_fast_mode":          True,
        "_dt_ms":              0.025,
        "_tstop_ms":           5.0,
        "_picard_max_iters":   3,
    }),
    ("tier6_dt005", {
        "axon_gnabar_scale":   1.0,
        "axon_gkv_scale":      1.0,
        "axon_gpas_scale":     1.0,
        "axon_cm_scale":       1.0,
        "global_gnabar_scale": 1.0,
        "_fast_mode":          True,
        "_dt_ms":              0.005,
        "_tstop_ms":           5.0,
        "_picard_max_iters":   3,
    }),
    ("tier7_isegstim", {
        "axon_gnabar_scale":   1.0,
        "axon_gkv_scale":      1.0,
        "axon_gpas_scale":     1.0,
        "axon_cm_scale":       1.0,
        "global_gnabar_scale": 1.0,
        "_fast_mode":          True,
        "_dt_ms":              0.025,
        "_tstop_ms":           5.0,
        "_picard_max_iters":   3,
        "_stim_site":          "iseg",
    }),
    ("tier8_long", {
        "axon_gnabar_scale":   1.0,
        "axon_gkv_scale":      1.0,
        "axon_gpas_scale":     1.0,
        "axon_cm_scale":       1.0,
        "global_gnabar_scale": 1.0,
        "_fast_mode":          True,
        "_dt_ms":              0.025,
        "_tstop_ms":           20.0,
        "_picard_max_iters":   3,
    }),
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
    print(f"Param-space corner sweep — {len(TIERS)} tiers, ~33 hr total", flush=True)
    sweep_t0 = time.time()
    for name, params in TIERS:
        run_tier(name, params)
    print(f"\nSweep total wall: {(time.time() - sweep_t0):.0f}s")


if __name__ == "__main__":
    main()
