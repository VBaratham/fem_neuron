"""4-panel comparison: NEURON, no-Picard dt=0.025, no-Picard dt=0.005, Picard dt=0.025.

Reads:
    comparisons/ms_j7/trace_neuron.npz
    comparisons/ms_j7/trace_fem_dt025.npz
    comparisons/ms_j7/trace_fem_dt005.npz
    comparisons/ms_j7/trace_fem_picard.npz
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

PROJECT = Path("/Users/vbaratham/claude/fem_neuron")
TRACE_DIR = PROJECT / "comparisons/ms_j7"
FIG_DIR = PROJECT / "docs/figs"


def smoothness(v: np.ndarray) -> float:
    return float(np.std(np.diff(v, n=2)))


def main() -> None:
    n = np.load(TRACE_DIR / "trace_neuron.npz")
    f25 = np.load(TRACE_DIR / "trace_fem_dt025.npz")
    f5 = np.load(TRACE_DIR / "trace_fem_dt005.npz")
    fp = np.load(TRACE_DIR / "trace_fem_picard.npz")

    rows = [
        ("NEURON (truth)",          n["t_ms"],  n["v_mV"]),
        ("FEM dt=0.025, no Picard", f25["t_ms"], f25["v_mV"]),
        ("FEM dt=0.005, no Picard", f5["t_ms"],  f5["v_mV"]),
        ("FEM dt=0.025, Picard=3",  fp["t_ms"],  fp["v_mV"]),
    ]

    print(f"{'trace':<28} {'V_peak':>8} {'V_end':>8} {'smoothness':>11}")
    for label, t, v in rows:
        print(f"{label:<28} {v.max():+8.2f} {v[-1]:+8.2f} {smoothness(v):>11.3f}")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=True)
    for ax, (label, t, v) in zip(axes.flat, rows):
        ax.plot(t, v, lw=0.8)
        ax.set_title(f"{label}\nV_peak={v.max():+.1f}  smooth={smoothness(v):.2f}")
        ax.set_xlabel("t (ms)")
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("V_m at iseg (mV)")
    axes[1, 0].set_ylabel("V_m at iseg (mV)")
    fig.suptitle("M&S j7 Picard-iteration comparison (eval-#007 params, h_mem=1.5)")
    fig.tight_layout()
    out = FIG_DIR / "ms_j7_picard_comparison.png"
    fig.savefig(out, dpi=140)
    print(f"\nFigure → {out}")


if __name__ == "__main__":
    main()
