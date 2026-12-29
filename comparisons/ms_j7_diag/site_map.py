"""j7, 1 nA: spike peak in every section, FEM against NEURON.

Reads ``trace_{neuron,fem}.sites.npz`` (V_m at each section's midpoint).

Usage::
    python comparisons/ms_j7_diag/site_map.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
INK, MUTED, GRID = "#1a1a19", "#6b6a66", "#e4e3de"


def peaks(backend: str) -> dict[str, float]:
    z = np.load(HERE / f"trace_{backend}.sites.npz", allow_pickle=False)
    return dict(zip(map(str, z["site_names"]), z["v_sites_mV"].max(axis=1)))


def main() -> None:
    n, f = peaks("neuron"), peaks("fem")
    dend = [k for k in n if k.startswith("a") and k[1].isdigit()]
    x, y = np.array([n[k] for k in dend]), np.array([f[k] for k in dend])
    d = y - x
    print(f"{len(dend)} dendrite sections: median FEM - NEURON {np.median(d):+.1f} mV, "
          f"{np.mean(abs(d) < 2):.0%} within 2 mV, {np.mean(abs(d) < 5):.0%} within 5 mV")
    fig, ax = plt.subplots(figsize=(6, 5.6), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    lim = (-55, 65)
    ax.plot(lim, lim, color=MUTED, lw=1)
    ax.scatter(x, y, s=42, color="#2a78d6", edgecolor="#fcfcfb", lw=1, label="dendrites", zorder=3)
    axon = ["soma", "hill", "iseg"]
    ax.scatter([n[k] for k in axon], [f[k] for k in axon], s=70, marker="D", color="#eb6834",
               edgecolor="#fcfcfb", lw=1, label="soma, hillock, initial segment", zorder=4)
    for k in axon + [dend[int(np.argmax(abs(d)))]]:
        ax.annotate(k, (n[k], f[k]), xytext=(9, -11), textcoords="offset points", color=INK)
    ax.set(xlim=lim, ylim=lim, xlabel="NEURON spike peak (mV)", ylabel="FEM spike peak (mV)")
    ax.set_title("j7, 1 nA: spike peak in every section", fontweight="bold", color=INK, loc="left")
    ax.grid(color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(HERE / "site_map.png", dpi=130)
    print(f"saved {HERE / 'site_map.png'}")


if __name__ == "__main__":
    main()
