"""M&S 1996 fig1b protocol (0.07 nA at the soma) on j7, NEURON vs FEM.

Left: the whole run, plus NEURON at the current that reproduces the FEM's
spike time. Right: the same spikes aligned on the initial-segment peak.
Needs trace_fem.fig1b_traced.npz (``runner.py ms_j7 --tag fig1b_traced``).

Usage::
    python comparisons/ms_j7/fig1b_compare.py --neuron   # NEURON to 45 ms
    python comparisons/ms_j7/fig1b_compare.py            # plot
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SURFACE, INK, INK_MUTED, GRID = "#fcfcfb", "#1f1f1e", "#6b6a64", "#e4e3de"
KEYS = ("t_ms", "v_mV", "v_soma_mV", "v_hill_mV", "v_e_uV", "probes_um")
RUNS = [
    ("trace_neuron.fig1b_0.07.npz", "NEURON, 0.070 nA", "#2a78d6", "-"),
    ("trace_neuron.fig1b_0.074.npz", "NEURON, 0.074 nA", "#2a78d6", (0, (1, 1.5))),
    ("trace_fem.fig1b_traced.npz", "FEM, 0.070 nA", "#eb6834", "-"),
]


def run_neuron(amp: float) -> None:
    import importlib.util
    spec = importlib.util.spec_from_file_location("_j7", HERE / "scenario.py")
    scen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scen)
    os.chdir(scen.WORKING_DIR)
    from neuron import h
    out = scen.run_protocol(h, amp_nA=amp, delay_ms=5.0, tstop_ms=45.0)
    np.savez(HERE / f"trace_neuron.fig1b_{amp:g}.npz", **{k: out[k] for k in KEYS})


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), facecolor=SURFACE, sharey=True,
                             constrained_layout=True, width_ratios=(1.6, 1, 1))
    for name, label, color, ls in RUNS:
        d = np.load(HERE / name)
        t, v, soma = d["t_ms"], d["v_mV"], d["v_soma_mV"]
        i = int(v.argmax())
        axes[0].plot(t, v, color=color, lw=2, ls=ls, label=label)
        axes[1].plot(t - t[i], v, color=color, lw=2, ls=ls)
        axes[2].plot(t - t[i], soma, color=color, lw=2, ls=ls)
        near = (t > t[i] - 1) & (t < t[i] + 3)
        v_e = d["v_e_uV"] if d["v_e_uV"].shape[0] == len(t) else d["v_e_uV"].T
        pp = np.ptp(v_e[near], axis=0)
        print(f"{label:18s} iseg {v[i]:+.1f} @ {t[i]:.2f} | soma {soma.max():+.1f}, "
              f"3 ms later {np.interp(t[i] + 3, t, soma):.1f} | iseg fall "
              f"{np.gradient(v, t).min():.0f} mV/ms | V_e p-p (uV) "
              + " ".join(f"{np.linalg.norm(p):.0f}um:{x:.2f}" for p, x in zip(d["probes_um"], pp)))
    titles = ("V_m, initial segment", "Aligned: initial segment", "Aligned: soma")
    for ax, title in zip(axes, titles):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(INK_MUTED)
        ax.tick_params(colors=INK_MUTED, labelsize=8)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=10, color=INK, fontweight="bold")
        ax.set_xlabel("t (ms)", fontsize=8, color=INK_MUTED)
    axes[0].set_xlim(0, 45)
    for ax in axes[1:]:
        ax.set_xlim(-1, 3)
        ax.set_xlabel("t from initial-segment peak (ms)", fontsize=8, color=INK_MUTED)
    axes[0].set_ylabel("V_m (mV)", fontsize=8, color=INK_MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper left", ncols=3, frameon=False,
               fontsize=9, labelcolor=INK)
    out = HERE / "fig1b_compare.png"
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    print(f"saved {out}")


if __name__ == "__main__":
    if "--neuron" in sys.argv:      # one process per run: the HOC loads once
        for a in ("0.07", "0.074"):
            subprocess.run([sys.executable, __file__, "--amp", a], check=True)
    elif "--amp" in sys.argv:
        run_neuron(float(sys.argv[sys.argv.index("--amp") + 1]))
    else:
        main()
