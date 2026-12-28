"""LHS-reuse policies on the M&S j7 diagnostic: per-step reassembly vs a
fixed stride of 5 vs the adaptive 1 mV trigger.

Reads ``trace_fem.stride1_newmesh.npz`` (per-step), ``trace_fem.adaptive.npz``
(reassemble_lhs_dv_mV=1) and ``trace_fem.stride5.npz`` (fixed stride 5, run
on the pre-joint-overlap mesh), writes ``stride_compare.png``.

Usage::
    python comparisons/ms_j7_diag/stride_compare.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
SURFACE, INK, INK_MUTED, GRID = "#fcfcfb", "#1f1f1e", "#6b6a64", "#e4e3de"
RUNS = [  # (file, label, color, dash)
    ("trace_neuron.npz", "NEURON", "#2a78d6", "-"),
    ("trace_fem.stride1_newmesh.npz", "FEM, reassemble every step", "#eb6834", "-"),
    ("trace_fem.adaptive.npz", "FEM, adaptive (1 mV trigger)", "#1baf7a", (0, (4, 2))),
    ("trace_fem.stride5.npz", "FEM, fixed stride 5", "#6250d6", (0, (1, 1.5))),
]


def main() -> None:
    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(12, 4), facecolor=SURFACE,
                                           constrained_layout=True)
    for ax, ylim, title in ((ax_full, None, "V_m at iseg(0.5)"),
                            (ax_zoom, (-80, 80), "same, clipped to ±80 mV")):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(INK_MUTED)
        ax.tick_params(colors=INK_MUTED, labelsize=8)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for name, label, color, ls in RUNS:
            f = HERE / name
            if not f.is_file():
                continue
            d = np.load(f)
            ax.plot(d["t_ms"], d["v_mV"], color=color, lw=2, ls=ls, label=label)
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_xlim(1.8, 3.6)
        ax.set_title(title, loc="left", fontsize=10, color=INK, fontweight="bold")
        ax.set_xlabel("t (ms)", fontsize=8, color=INK_MUTED)
        ax.set_ylabel("V_m (mV)", fontsize=8, color=INK_MUTED)
    handles, labels = ax_full.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper left", ncols=4, frameon=False,
               fontsize=9, labelcolor=INK)
    out = HERE / "stride_compare.png"
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
