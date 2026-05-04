"""Run M&S na+kv+pas on a single cylinder to test if the codegen-
translated channels produce clean AP+AHP without j7's multi-section
load.

Two conditions, sequential:
  Vanilla: gNa×1, gKv×1 — M&S iseg defaults
  Tier5:  gNa×10 effective, gKv×0.1 — Tier 5 boosted params

Both with Picard=3, dt=0.025, tstop=20 ms.
"""
from __future__ import annotations
import json, os, shutil, subprocess, time
from pathlib import Path

PROJECT = Path("/Users/vbaratham/claude/fem_neuron")
TRACE_DIR = PROJECT / "comparisons/ms_iseg_cylinder"
PARAM_FILE = Path("/tmp/ms_fit_params.json")

CONFIGS = [
    ("vanilla", {
        "axon_gnabar_scale":   1.0,
        "axon_gkv_scale":      1.0,
        "global_gnabar_scale": 1.0,
        "_dt_ms":              0.025,
        "_picard_max_iters":   3,
    }),
    ("tier5_boosted", {
        "axon_gnabar_scale":   5.0,
        "axon_gkv_scale":      0.1,
        "global_gnabar_scale": 2.0,
        "_dt_ms":              0.025,
        "_picard_max_iters":   3,
    }),
]


def run_config(name: str, params: dict) -> None:
    PARAM_FILE.write_text(json.dumps(params))
    print(f"\n{'='*60}\nms_iseg_cylinder {name}\n{'='*60}", flush=True)
    print(f"params: {params}", flush=True)
    t0 = time.time()
    cmd = ["conda", "run", "--no-capture-output", "-n", "fem_neuron-env",
           "python", "-u", "comparisons/runner.py", "ms_iseg_cylinder"]
    res = subprocess.run(cmd, cwd=str(PROJECT), text=True)
    elapsed = time.time() - t0
    if res.returncode != 0:
        print(f"!!! {name} FAILED (exit {res.returncode}) after {elapsed:.0f}s",
              flush=True)
        return
    print(f"\n{name} wall: {elapsed:.0f}s", flush=True)
    out = TRACE_DIR / f"trace_fem_{name}.npz"
    shutil.copy(TRACE_DIR / "trace_fem.npz", out)
    print(f"saved: {out}", flush=True)


def main() -> None:
    for name, params in CONFIGS:
        run_config(name, params)


if __name__ == "__main__":
    main()
