"""Plot temporal and spatial V_m traces from one or more simulators.

Two complementary views:

- `plot_temporal`: V_m(t) at each sample x position, overlaying the
  simulators (FEM, NEURON, optional analytic) on the same axes.
- `plot_spatial`: V_m(x) at each of a few sample times.

Both return the matplotlib `Figure` so the caller can save / show.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def plot_temporal(
    results: dict,
    title: str = "V_m(t) at sample positions",
    e_leak_mV: float | None = None,
    out_path=None,
):
    """One panel per sample x position; overlay all simulators in `results`."""
    import matplotlib.pyplot as plt

    labels = list(results.keys())
    ref = results[labels[0]]
    n_x = ref.V_m_xt_V.shape[0]

    fig, axes = plt.subplots(
        nrows=n_x, ncols=1, sharex=True, figsize=(7, 1.8 * n_x), squeeze=False
    )
    axes = axes[:, 0]
    colors = {"FEM": "C0", "NEURON": "C1", "analytic": "C2"}
    styles = {"FEM": "-", "NEURON": "--", "analytic": ":"}

    for ix in range(n_x):
        ax = axes[ix]
        for label, res in results.items():
            ax.plot(
                res.t_s * 1e3,                                  # ms
                res.V_m_xt_V[ix, :] * 1e3,                      # mV
                label=label,
                color=colors.get(label, None),
                linestyle=styles.get(label, "-"),
                linewidth=1.5 if label == "FEM" else 1.2,
            )
        if e_leak_mV is not None:
            ax.axhline(e_leak_mV, color="k", linestyle=":", linewidth=0.6, alpha=0.5)
        ax.set_ylabel(f"V_m [mV]\nx={ref.x_um[ix]:.0f} µm", fontsize=8)
        if ix == 0:
            ax.set_title(title)
            ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("t [ms]")
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(str(out_path), dpi=130, bbox_inches="tight")
    return fig


def plot_spatial(
    results: dict,
    snapshot_times_ms: Iterable[float],
    title: str = "V_m(x) at snapshot times",
    e_leak_mV: float | None = None,
    out_path=None,
):
    """One panel per snapshot time; overlay simulators."""
    import matplotlib.pyplot as plt

    snapshots = list(snapshot_times_ms)
    n_t = len(snapshots)
    fig, axes = plt.subplots(
        nrows=n_t, ncols=1, sharex=True, figsize=(7, 1.8 * n_t), squeeze=False
    )
    axes = axes[:, 0]

    for ti, t_target_ms in enumerate(snapshots):
        ax = axes[ti]
        for label, res in results.items():
            # Pick the recorded timestep nearest the requested target time.
            j = int(np.argmin(np.abs(res.t_s * 1e3 - t_target_ms)))
            ax.plot(
                res.x_um,
                res.V_m_xt_V[:, j] * 1e3,
                marker="o",
                label=f"{label} (t={res.t_s[j]*1e3:.2f} ms)",
                linewidth=1.4,
            )
        if e_leak_mV is not None:
            ax.axhline(e_leak_mV, color="k", linestyle=":", linewidth=0.6, alpha=0.5)
        ax.set_ylabel(f"V_m [mV]\nt≈{t_target_ms:g} ms", fontsize=8)
        if ti == 0:
            ax.set_title(title)
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("x [µm]")
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(str(out_path), dpi=130, bbox_inches="tight")
    return fig
