"""Membrane tagging and axon placement on the M&S j7 diagnostic.

Overlays NEURON with four FEM runs: membrane tagged by nearest
centerline (``trace_fem.oldtags.npz``), by the surface it lies on
(``trace_fem.tagfix.npz``), the latter with the untraced axon slid
11.3 µm out to the soma surface (``trace_fem.axonshift.npz``), and that
with the soma membrane scaled to NEURON's area (``trace_fem.somaarea.npz``).
``--neuron-caps`` writes ``trace_neuron.somacaps.npz``, the reverse test:
NEURON with the FEM soma's area, end caps included (not plotted).

Usage::
    python comparisons/ms_j7_diag/axon_shift_compare.py [--neuron-caps]
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SURFACE, INK, INK_MUTED, GRID = "#fcfcfb", "#1f1f1e", "#6b6a64", "#e4e3de"
RUNS = [  # (file, label, color, dash)
    ("trace_neuron.tagfix.npz", "NEURON", "#2a78d6", "-"),
    ("trace_fem.oldtags.npz", "FEM, old tagging", "#6250d6", (0, (4, 2))),
    ("trace_fem.tagfix.npz", "FEM, fixed tagging", "#1baf7a", "-"),
    ("trace_fem.axonshift.npz", "FEM, fixed tagging + axon moved", "#eb6834", (0, (4, 2))),
    ("trace_fem.somaarea.npz", "FEM, + soma area matched", "#eb6834", "-"),
]
SITES = [("v_mV", "initial segment"), ("v_hill_mV", "hillock"), ("v_soma_mV", "soma")]
FEM_SOMA_UM2 = 1543.0   # meshed j7 soma surface, side + both end caps


def neuron_with_soma_caps() -> None:
    import importlib.util
    spec = importlib.util.spec_from_file_location("_diag", HERE / "scenario.py")
    scen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scen)
    os.chdir(scen.WORKING_DIR)
    from neuron import h

    init = h.finitialize

    class Scaled:
        """`h`, but with soma cm and conductances scaled before init."""
        def __getattr__(self, name):
            return getattr(h, name)

        def __setattr__(self, name, value):
            setattr(h, name, value)

        def finitialize(self, v):
            soma = next(s for s in h.allsec() if s.name() == "soma")
            k = FEM_SOMA_UM2 / sum(seg.area() for seg in soma)
            for seg in soma:
                seg.cm *= k
                seg.pas.g *= k
                for mech in ("na", "kv", "km", "kca", "ca"):
                    getattr(seg, mech).gbar *= k
            print(f"soma membrane x{k:.2f}")
            return init(v)

    out = scen.run(Scaled())
    np.savez(HERE / "trace_neuron.somacaps.npz",
             **{k: out[k] for k in ("t_ms", "v_mV", "v_soma_mV", "v_hill_mV")})


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), facecolor=SURFACE,
                             sharey=True, constrained_layout=True)
    for name, label, color, ls in RUNS:
        if not (HERE / name).is_file():
            continue
        d = np.load(HERE / name)
        row = []
        for ax, (key, _) in zip(axes, SITES):
            v, t = d[key], d["t_ms"]
            ax.plot(t, v, color=color, lw=2, ls=ls, label=label)
            i = int(v.argmax())
            row.append(f"{v[i]:+6.1f} @ {t[i]:.3f}, then {v[i:].min():6.1f}")
        print(f"{label:34s}", " | ".join(row), f"| soma@2ms {np.interp(2, d['t_ms'], d['v_soma_mV']):.1f}")
    for ax, (_, title) in zip(axes, SITES):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(INK_MUTED)
        ax.tick_params(colors=INK_MUTED, labelsize=8)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlim(1, 5)
        ax.set_title(f"V_m, {title}", loc="left", fontsize=10, color=INK, fontweight="bold")
        ax.set_xlabel("t (ms)", fontsize=8, color=INK_MUTED)
    axes[0].set_ylabel("V_m (mV)", fontsize=8, color=INK_MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper left", ncols=5, frameon=False,
               fontsize=9, labelcolor=INK)
    out = HERE / "axon_shift_compare.png"
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    print(f"saved {out}")


if __name__ == "__main__":
    if "--neuron-caps" in sys.argv:
        neuron_with_soma_caps()
    main()
