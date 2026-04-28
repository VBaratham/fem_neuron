"""Try M&S j7 mesh under various config combinations.

Goal: figure out which config.mesh.* settings unblock j7's
"Impossible to mesh periodic surface" failure. We don't need to run
the full FEM solve — just walk the shim ingest until it builds the
BranchedScenario and dispatches to the gmsh mesher; if gmsh succeeds,
the cell is mesh-able under those settings.

Trials:
  1. cylinder_cone (today's default) — expected failure on j7.
  2. polygonal_prism, N=12 — primary candidate.
  3. polygonal_prism, N=8 — cheaper mesh; coarser circle.
  4. polygonal_prism, N=20 — closer to round; stress-test.
  5. polygonal_prism + disconnected_ics_max_bridge_um=2.0.
  6. polygonal_prism + larger h_membrane (3.0 µm) — fewer DOFs.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
import traceback
from pathlib import Path


def _trial(label: str, config_kwargs: dict, ms_dir: Path, tstop_ms: float) -> dict:
    """Run one trial, return a dict {label, status, time_s, error}."""
    print(f"\n{'='*72}")
    print(f"Trial: {label}")
    print(f"  config: {config_kwargs}")
    print(f"{'='*72}")

    # Run each trial in a subprocess so gmsh failures can't poison
    # the next trial's interpreter.
    # IMPORTANT: chdir into the M&S dir BEFORE importing fem_neuron so
    # auto-discovery picks up _fem_neuron_generated/ + arm64/libnrnmech.
    code = (
        "import sys, time, traceback, os;"
        "from pathlib import Path;"
        f"ms_dir = Path({str(ms_dir)!r}); os.chdir(ms_dir);"
        "from fem_neuron import h, config;"
        "config.reset();"
        + "".join(
            f"setattr(config.{group}, {key!r}, {val!r});"
            for (group, key), val in config_kwargs.items()
        )
        + f"""
wrapper = ms_dir / '_trial_wrapper.hoc'
wrapper.write_text('''
load_file("nrngui.hoc")
load_file("demofig1.hoc")
fig1b()
tstop = {tstop_ms}
''')
t0 = time.time()
try:
    h.load_file(str(wrapper))
    print(f'parsed: {{len(h._sections)}} sections, {{len(h._iclamps)}} iclamps')
    print(f'tstop={{h.tstop}} ms, dt={{h.dt}} ms')
    h.run()
    elapsed = time.time() - t0
    print(f'OK in {{elapsed:.1f}}s')
    sys.exit(0)
except Exception as e:
    elapsed = time.time() - t0
    print(f'FAIL after {{elapsed:.1f}}s: {{type(e).__name__}}: {{e}}')
    traceback.print_exc()
    sys.exit(1)
"""
    )
    import subprocess
    t0 = time.time()
    result = subprocess.run(
        [sys.executable, "-u", "-c", code],
        capture_output=True, text=True, timeout=900,
    )
    elapsed = time.time() - t0
    status = "OK" if result.returncode == 0 else "FAIL"

    # Truncate output for the report
    out_tail = result.stdout[-4000:] if result.stdout else ""
    err_tail = result.stderr[-2000:] if result.stderr else ""
    print(f"\n[{label}] returncode={result.returncode} elapsed={elapsed:.1f}s")
    print(f"--- stdout tail ---\n{out_tail}")
    if err_tail:
        print(f"--- stderr tail ---\n{err_tail}")

    return {
        "label": label,
        "status": status,
        "elapsed_s": elapsed,
        "rc": result.returncode,
        "config": config_kwargs,
    }


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--ms-dir", type=Path, default=Path("/tmp/ms_2488/cells"))
    p.add_argument("--tstop", type=float, default=0.05)
    p.add_argument(
        "--trials", type=str, default="2,3,4,5,6",
        help="Comma-separated trial numbers from 1..6. Default skips 1 (which "
             "is known to fail — cylinder_cone on j7).",
    )
    args = p.parse_args()

    ms_dir = args.ms_dir.resolve()
    if not (ms_dir / "demofig1.hoc").is_file():
        print(f"error: {ms_dir}/demofig1.hoc not found", file=sys.stderr)
        return 2

    all_trials = {
        "1": ("cylinder_cone (default)", {
            ("mesh", "primitive_shape"): "cylinder_cone",
        }),
        "2": ("polygonal_prism N=12", {
            ("mesh", "primitive_shape"): "polygonal_prism",
            ("mesh", "cross_section_n"): 12,
        }),
        "3": ("polygonal_prism N=8", {
            ("mesh", "primitive_shape"): "polygonal_prism",
            ("mesh", "cross_section_n"): 8,
        }),
        "4": ("polygonal_prism N=20", {
            ("mesh", "primitive_shape"): "polygonal_prism",
            ("mesh", "cross_section_n"): 20,
        }),
        "5": ("polygonal_prism N=12 + bridging 2.0 µm", {
            ("mesh", "primitive_shape"): "polygonal_prism",
            ("mesh", "cross_section_n"): 12,
            ("mesh", "disconnected_ics_max_bridge_um"): 2.0,
        }),
        "6": ("polygonal_prism N=12 + h_membrane 3.0 µm", {
            ("mesh", "primitive_shape"): "polygonal_prism",
            ("mesh", "cross_section_n"): 12,
            ("mesh", "h_membrane_um"): 3.0,
        }),
    }

    chosen = [k for k in args.trials.split(",") if k.strip()]
    results = []
    for k in chosen:
        if k not in all_trials:
            print(f"unknown trial {k!r}; available: {list(all_trials)}")
            continue
        label, cfg = all_trials[k]
        results.append(_trial(label, cfg, ms_dir, args.tstop))

    print(f"\n{'='*72}\nSUMMARY")
    print(f"{'='*72}")
    print(f"{'Trial':<48} {'Status':<6} {'Time':>8}")
    for r in results:
        print(f"{r['label']:<48} {r['status']:<6} {r['elapsed_s']:>7.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
