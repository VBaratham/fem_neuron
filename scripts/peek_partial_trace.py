"""Read a partial trace from a long-running FEM simulation.

Usage:
    python scripts/peek_partial_trace.py [path]

Default path: /Users/vbaratham/claude/fem_neuron/comparisons/ms_j7/trace_fem_partial.npz
(set FEM_NEURON_PARTIAL_TRACE_PATH env var when launching the run for this.)

Or auto-detect from running tempdirs:
    python scripts/peek_partial_trace.py --auto
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np


def find_auto() -> Path | None:
    candidates = []
    for tmp in Path("/var/folders").rglob("trace_fem_partial.npz"):
        candidates.append(tmp)
    for tmp in Path("/Users/vbaratham/claude/fem_neuron/comparisons").rglob(
        "trace_fem_partial.npz"
    ):
        candidates.append(tmp)
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def main(argv: list[str]) -> int:
    if len(argv) > 1 and argv[1] == "--auto":
        path = find_auto()
        if path is None:
            print("No partial trace found.")
            return 1
    elif len(argv) > 1:
        path = Path(argv[1])
    else:
        path = Path(
            "/Users/vbaratham/claude/fem_neuron/comparisons/ms_j7/trace_fem_partial.npz"
        )
    if not path.is_file():
        print(f"Not found: {path}")
        print("Try `--auto` to locate any active partial trace.")
        return 1

    f = np.load(path)
    print(f"Path: {path}")
    print(f"Modified: ", end=""); import datetime, os
    print(datetime.datetime.fromtimestamp(os.path.getmtime(path)))
    print(f"Step: {int(f['step'])} / {int(f['n_steps_total'])}")
    t = f["t_ms"]; v = f["v_mV"]
    print(f"t range: {t[0]:.3f} → {t[-1]:.3f} ms ({len(t)} samples)")
    print(f"V range: {v.min():+.2f} → {v.max():+.2f} mV  (V_end={v[-1]:+.2f})")
    print()
    print("--- subsampled trace ---")
    stride = max(1, len(t) // 25)
    for i in range(0, len(t), stride):
        print(f"  t={t[i]:7.3f}  V={v[i]:+8.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
