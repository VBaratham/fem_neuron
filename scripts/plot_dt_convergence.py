"""Plot V_m traces from dt-convergence test side by side with NEURON.

Reads:
    comparisons/ms_j7/trace_neuron.npz       (NEURON ground truth)
    comparisons/ms_j7/trace_fem_dt025.npz    (FEM at dt=0.025)
    comparisons/ms_j7/trace_fem_dt005.npz    (FEM at dt=0.005)

Quantifies smoothness via std(d²V/dt²) for each trace; prints values
and saves a 1×3 panel figure to docs/figs/ms_j7_dt_convergence.png.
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

    print(f"NEURON       : V_peak={n['v_mV'].max():.2f}  V_end={n['v_mV'][-1]:.2f}  smoothness={smoothness(n['v_mV']):.3f}")
    print(f"FEM dt=0.025 : V_peak={f25['v_mV'].max():.2f}  V_end={f25['v_mV'][-1]:.2f}  smoothness={smoothness(f25['v_mV']):.3f}")
    print(f"FEM dt=0.005 : V_peak={f5['v_mV'].max():.2f}  V_end={f5['v_mV'][-1]:.2f}  smoothness={smoothness(f5['v_mV']):.3f}")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for ax, label, t, v in [
        (axes[0], "NEURON (truth)",   n["t_ms"],  n["v_mV"]),
        (axes[1], "FEM dt=0.025",     f25["t_ms"], f25["v_mV"]),
        (axes[2], "FEM dt=0.005",     f5["t_ms"],  f5["v_mV"]),
    ]:
        ax.plot(t, v, lw=0.8)
        ax.set_title(f"{label}\nsmoothness={smoothness(v):.2f}")
        ax.set_xlabel("t (ms)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("V_m at iseg (mV)")
    fig.suptitle("M&S j7 dt-convergence (eval-#007 params, h_mem=1.5)")
    fig.tight_layout()
    out = FIG_DIR / "ms_j7_dt_convergence.png"
    fig.savefig(out, dpi=140)
    print(f"\nFigure → {out}")


if __name__ == "__main__":
    main()
