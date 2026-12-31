"""One-page NEURON vs fem_neuron summary across every comparison scenario.

Reads each scenario's saved ``trace_neuron.npz`` / ``trace_fem.npz`` (run
``comparisons/runner.py <name>`` first) and writes
``docs/figs/comparison_summary.png``: V_m at each scenario's recording
site, one small multiple per scenario, with the key agreement number in
each panel's subtitle. Scenarios without saved traces are marked pending.
Also writes ``docs/figs/ecp_summary.png``: V_e at each scenario's nearest
probe, and its peak-to-peak size at every probe.

Usage::

    python comparisons/summary.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = Path(__file__).parent
OUT = HERE.parent / "docs" / "figs" / "comparison_summary.png"
OUT_ECP = OUT.with_name("ecp_summary.png")

# (scenario, panel title, site label). Order = reading order of the grid.
SCENARIOS = [
    ("passive_cylinder", "Passive cylinder", "soma(0.5)"),
    ("two_section", "Two sections (soma + axon), passive", "axon(0.5)"),
    ("hh_single", "HH single compartment", "soma(0.5)"),
    ("hh_cylinder", "HH cable", "sec(0.5)"),
    ("ms_iseg_cylinder", "M&S channels on a cylinder", "sec(0.5)"),
    ("ms_j7_diag", "M&S 1996 j7 (87 sections), 1 nA", "iseg(0.5)"),
    ("ms_j7", "M&S 1996 j7, paper fig1b (0.07 nA)", "iseg(0.5)"),
    ("hay2011", "Hay 2011 L5 pyramidal (196 sections)", "soma(0.5)"),
    ("bbp_l5_ttpc1", "BBP L5 TTPC1 pyramidal (239 sections)", "soma(0.5)"),
]

# (scenario, panel title, what probe distances are measured from, note).
# ms_j7 is left out: its saved V_e predates the far-field mesh fix.
ECP_SCENARIOS = [
    ("passive_cylinder", "Passive cylinder", "axis", ""),
    ("two_section", "Two sections (soma + axon), passive", "soma axis", ""),
    ("hh_single", "HH single compartment", "axis", "slow dip: ion diffusion"),
    ("hh_train", "HH single compartment, five spikes", "axis", "ion diffusion builds up"),
    ("hh_cylinder", "HH cable", "axis", "slow tail: ion diffusion"),
    ("ms_iseg_cylinder", "M&S channels on a cylinder", "axis",
     "slow dip: ion diffusion"),
    ("ms_j7_diag", "M&S 1996 j7 (87 sections), 1 nA", "origin",
     "the soma shadows the axon"),
    ("hay2011", "Hay 2011 L5 pyramidal (196 sections)", "origin", ""),
    ("bbp_l5_ttpc1", "BBP L5 TTPC1 pyramidal (239 sections)", "origin", ""),
]

NEURON_COLOR = "#2a78d6"   # categorical slot 1 (validated pair, light surface)
FEM_COLOR = "#eb6834"      # categorical slot 2
INK, INK_MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
SURFACE = "#fcfcfb"


def _spike(t: np.ndarray, v: np.ndarray, thresh: float = 0.0):
    """(time, peak) of the first spike crossing ``thresh`` mV, or None."""
    above = np.flatnonzero(v > thresh)
    if above.size == 0:
        return None
    i0 = above[0]
    i1 = above[np.flatnonzero(np.diff(above) > 1)[0]] if np.any(np.diff(above) > 1) else above[-1]
    k = i0 + int(np.argmax(v[i0:i1 + 1]))
    return float(t[k]), float(v[k])


def _metric(t_n, v_n, t_f, v_f) -> str:
    s_n, s_f = _spike(t_n, v_n), _spike(t_f, v_f)
    if s_n and s_f:
        return (f"peak NEURON {s_n[1]:+.0f} mV, FEM {s_f[1]:+.0f} mV; "
                f"FEM {s_f[0] - s_n[0]:+.2f} ms")
    if s_n and not s_f:
        return "NEURON spikes, FEM does not"
    if s_f and not s_n:
        return "FEM spikes, NEURON does not"
    return f"end V_m: NEURON {v_n[-1]:.1f}, FEM {v_f[-1]:.1f} mV"


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_MUTED)
    ax.tick_params(colors=INK_MUTED, labelsize=8, which="both")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _legend(fig, neuron_label: str) -> None:
    fig.legend(handles=[
        plt.Line2D([], [], color=NEURON_COLOR, lw=2, label=neuron_label),
        plt.Line2D([], [], color=FEM_COLOR, lw=2, ls=(0, (4, 2)),
                   label="fem_neuron (3D KNP-EMI)"),
    ], loc="outside upper left", ncols=2, frameon=False, fontsize=10, labelcolor=INK)


def _ve(z) -> np.ndarray:
    """V_e in µV, (probes, time)."""
    v = z["v_e_uV"]
    return v if v.shape[-1] == len(z["t_ms"]) else v.T


def _log_ticks(lo: float, hi: float) -> list[float]:
    """Round ticks for a log axis: 1-3-10, or denser on a short one."""
    for steps in ((1, 3), (1, 2, 5), (1, 2, 3, 4, 6, 8)):
        ticks = [m * 10.0**e for e in range(-4, 5) for m in steps if lo <= m * 10.0**e <= hi]
        if len(ticks) >= 3:
            break
    return ticks


def ecp_figure() -> None:
    n_rows = int(np.ceil(len(ECP_SCENARIOS) / 2))
    fig, axes = plt.subplots(n_rows, 4, figsize=(14, 2.9 * n_rows), facecolor=SURFACE,
                             constrained_layout=True, width_ratios=[2.2, 1, 2.2, 1])
    pairs = axes.reshape(-1, 2)
    for (ax, ar), (name, title, origin, note) in zip(pairs, ECP_SCENARIOS):
        _style(ax)
        _style(ar)
        n, f = (np.load(HERE / name / f"trace_{b}.npz") for b in ("neuron", "fem"))
        ve_n, ve_f = _ve(n), _ve(f)
        axial = 2 if origin != "origin" else None   # simple cells lie along z
        p = np.asarray(f["probes_um"], float)
        dist = np.linalg.norm(np.delete(p, axial, axis=1) if axial else p, axis=1)
        k = int(np.argmin(dist))
        pp_n, pp_f = np.ptp(ve_n, axis=1), np.ptp(ve_f, axis=1)

        ax.axhline(0, color=INK_MUTED, lw=0.6)
        ax.plot(n["t_ms"], ve_n[k], color=NEURON_COLOR, lw=2)
        ax.plot(f["t_ms"], ve_f[k], color=FEM_COLOR, lw=2, ls=(0, (4, 2)))
        # Titles run over the narrow plot beside them, so keep their width out of
        # the layout; the blank title reserves their height.
        ax.set_title(" ", fontsize=10, pad=20)
        ax.text(0.0, 1.10, title, transform=ax.transAxes, va="bottom", fontsize=10,
                color=INK, fontweight="bold", in_layout=False)
        sub = f"V_e {dist[k]:.0f} µm from the {origin} · peak-to-peak FEM {pp_f[k] / pp_n[k]:.2f}× NEURON"
        ax.text(0.0, 1.02, sub + (f" · {note}" if note else ""), transform=ax.transAxes,
                va="bottom", fontsize=8, color=INK_MUTED, in_layout=False)
        ax.set_xlabel("t (ms)", fontsize=8, color=INK_MUTED)
        ax.set_ylabel("V_e (µV)", fontsize=8, color=INK_MUTED)

        ar.loglog(dist, pp_n, "o-", color=NEURON_COLOR, lw=2, ms=5)
        ar.loglog(dist, pp_f, "s", ls=(0, (4, 2)), color=FEM_COLOR, lw=2, ms=4)
        ar.minorticks_off()
        for axis, lim in ((ar.xaxis, ar.get_xlim()), (ar.yaxis, ar.get_ylim())):
            ticks = _log_ticks(*lim)
            axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
            axis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ar.set_xlabel("distance (µm)", fontsize=8, color=INK_MUTED)
        ar.set_ylabel("peak-to-peak (µV)", fontsize=8, color=INK_MUTED)
    for ax in pairs[len(ECP_SCENARIOS):].flat:
        ax.set_visible(False)
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.06)
    _legend(fig, "NEURON (cable equation + line sources)")
    fig.savefig(OUT_ECP, dpi=130, facecolor=SURFACE)
    print(f"saved {OUT_ECP}")


def main() -> None:
    n_cols = 2
    n_rows = int(np.ceil(len(SCENARIOS) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 2.9 * n_rows),
                             facecolor=SURFACE, constrained_layout=True)
    for ax, (name, title, site) in zip(axes.flat, SCENARIOS):
        _style(ax)

        d = HERE / name
        if not ((d / "trace_neuron.npz").is_file() and (d / "trace_fem.npz").is_file()):
            ax.set_title(title, loc="left", fontsize=10, color=INK, fontweight="bold")
            ax.text(0.5, 0.5, "run pending", transform=ax.transAxes,
                    ha="center", va="center", color=INK_MUTED, fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
            continue
        n, f = np.load(d / "trace_neuron.npz"), np.load(d / "trace_fem.npz")
        ax.plot(n["t_ms"], n["v_mV"], color=NEURON_COLOR, lw=2, label="NEURON")
        ax.plot(f["t_ms"], f["v_mV"], color=FEM_COLOR, lw=2, ls=(0, (4, 2)),
                label="fem_neuron")
        ax.set_title(title, loc="left", fontsize=10, color=INK, fontweight="bold", pad=16)
        ax.text(0.0, 1.02, f"V_m at {site} · {_metric(n['t_ms'], n['v_mV'], f['t_ms'], f['v_mV'])}",
                transform=ax.transAxes, va="bottom", fontsize=8, color=INK_MUTED)
        ax.set_xlabel("t (ms)", fontsize=8, color=INK_MUTED)
        ax.set_ylabel("V_m (mV)", fontsize=8, color=INK_MUTED)
    for ax in list(axes.flat)[len(SCENARIOS):]:
        ax.set_visible(False)

    _legend(fig, "NEURON (cable equation)")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=130, facecolor=SURFACE)
    print(f"saved {OUT}")
    ecp_figure()


if __name__ == "__main__":
    main()
