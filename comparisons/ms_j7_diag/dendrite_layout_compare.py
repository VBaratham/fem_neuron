"""j7, 1 nA: dendrites all starting at one point vs. at their traced positions.

``*.axonfree.npz``: define_shape()'s layout (FEM_DENDRITES=shape).
``*.traced.npz``: FEM_DENDRITES=traced. NEURON's V_m is the same in both.
V_e isn't shown: these runs used a mesh whose V_e was too small.

Usage::
    python comparisons/ms_j7_diag/dendrite_layout_compare.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
INK, MUTED, GRID = "#1a1a19", "#6b6a66", "#e4e3de"
RUNS = [("axonfree", "one point", "#1baf7a", (0, (4, 2))),
        ("traced", "traced", "#eb6834", "-")]


def load(backend: str, tag: str):
    return np.load(HERE / f"trace_{backend}.{tag}.npz", allow_pickle=False)


def main() -> None:
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), facecolor="#fcfcfb")
    n = load("neuron", "traced")
    for ax, key, title in ((axes[0], "v_mV", "V_m, initial segment"),
                           (axes[1], "v_soma_mV", "V_m, soma")):
        ax.plot(n["t_ms"], n[key], color="#2a78d6", lw=2, label="NEURON")
        for tag, label, color, dash in RUNS:
            f = load("fem", tag)
            ax.plot(f["t_ms"], f[key], color=color, lw=2, ls=dash,
                    label=f"FEM, dendrites: {label}")
        ax.set(title=title, xlabel="t (ms)", ylabel="mV", xlim=(1.8, 4.0))
    for ax in axes:
        ax.set_facecolor("#fcfcfb")
        ax.grid(color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.title.set(fontweight="bold", color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", ncol=3,
               frameon=False, bbox_to_anchor=(0.03, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = HERE / "dendrite_layout_compare.png"
    fig.savefig(out, dpi=120)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
