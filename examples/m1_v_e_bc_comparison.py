"""Compare FEM V_e(r) under two outer-wall BC modes against LSA.

Setup: M1 passive cylinder + IClamp at sec(0), pad=200 µm so the wall is
~200 µm away from the cable. 12 probes log-spaced from r=6 to r=180 µm
at z=-300 µm (200 µm from injection).

Two FEM runs:
  (a) outer_wall_bc="dirichlet"  → patched: phi_e=0 at wall, but ECS
      ion concentrations on Neumann (no-flux). This is the natural
      ground-at-wall setup for "neuron in finite ECS region."
  (b) outer_wall_bc="pin_ecs"    → cgx upstream: pure Neumann at wall,
      phi_e gauge-pinned at one point. Wall acts as no-flux ("infinite"
      ECS approximation).

For each FEM run we record V_e at the probes. We also compute LSA on
NEURON i_membrane (independent of BC mode — the infinite-medium
reference). Plot all three on log-log axes.

For pin_ecs, the gauge is at an arbitrary point so phi_e has an
unspecified additive constant. To make the comparison apples-to-apples
we plot phi_e − phi_e[far_probe] (relative to the farthest probe).
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np


def main():
    fig_dir = Path(__file__).parent / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    from fem_neuron._validation import (
        CylinderScenario,
        cgx_sigma_e_S_per_m,
        line_source_potential,
        run_fem,
        run_neuron,
    )

    radii_um = np.geomspace(6.0, 180.0, 12)
    probes = tuple((float(r), 0.0, -300.0) for r in radii_um)

    base_kwargs = dict(
        L_um=1000.0, diam_um=10.0,
        Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
        e_leak_mV=-70.0, v_init_mV=-70.0,
        t_stop_ms=30.0, dt_ms=0.5,
        sample_x_norm=(0.0, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0),
        I_inj_nA=0.5, inj_x_norm=0.0, inj_extent_norm=0.10,
        n_lateral=41, ecs_pad_um=200.0, direct_solver=False,
        probe_positions_um=probes,
    )

    print("Running NEURON (once, for LSA reference) ...")
    neu = run_neuron(CylinderScenario(**base_kwargs), record_imem=True)
    neu_imem = neu.extra["imem_recording"]

    probes_arr = np.asarray(probes)
    V_e_lsa_uV = line_source_potential(
        probes_arr, neu_imem.p1_um, neu_imem.p2_um, neu_imem.imem_st,
        sigma_S_per_m=cgx_sigma_e_S_per_m(), r_min_um=1.0,
    )[:, -1] * 1e6

    rows = {}
    for label, bc in [("dirichlet (patched)", "dirichlet"), ("pin_ecs", "pin_ecs")]:
        print(f"\nRunning FEM with outer_wall_bc={bc!r} ...")
        with tempfile.TemporaryDirectory(prefix=f"fem_{bc}_") as tmp:
            scen = CylinderScenario(**base_kwargs, outer_wall_bc=bc)
            fem = run_fem(scen, work_dir=Path(tmp))
        V_e_fem_uV = fem.extra["V_e_probe_xt_V"][:, -1] * 1e6
        rows[label] = V_e_fem_uV
        v_m_inj = fem.V_m_xt_V[0, -1] * 1e3
        print(f"  V_m at sec(0) = {v_m_inj:.2f} mV")
        print(f"  phi_e at probes: min={V_e_fem_uV.min():.2f}, max={V_e_fem_uV.max():.2f}, "
              f"mean={V_e_fem_uV.mean():.2f} µV")

    # Tabulate raw and relative-to-farthest-probe values
    print()
    print(f"  {'r [µm]':>8s}  {'LSA':>10s}  {'FEM dirichlet':>15s}  {'FEM pin_ecs':>13s}")
    for i, r in enumerate(radii_um):
        print(f"  {r:8.1f}  {V_e_lsa_uV[i]:10.3f}  "
              f"{rows['dirichlet (patched)'][i]:15.3f}  "
              f"{rows['pin_ecs'][i]:13.3f}")

    # For pin_ecs the absolute value has an arbitrary gauge offset; subtract
    # the value at the farthest probe to get a reference-corrected version.
    rows_relative = {
        label: arr - arr[-1] for label, arr in rows.items()
    }
    V_e_lsa_relative = V_e_lsa_uV - V_e_lsa_uV[-1]

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.loglog(radii_um, np.abs(V_e_lsa_uV), "x:", color="C1", linewidth=1.4,
              label="LSA on NEURON i_mem")
    for label, arr in rows.items():
        ax.loglog(radii_um, np.abs(arr), "o-" if "dir" in label else "s--",
                  linewidth=1.5, label=f"FEM {label}")
    ax.set_xlabel("r [µm]")
    ax.set_ylabel("|V_e| [µV]")
    ax.set_title("Absolute V_e(r) at z=-300 µm")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which="both")

    ax = axes[1]
    ax.plot(radii_um, V_e_lsa_relative, "x:", color="C1", linewidth=1.4,
            label="LSA")
    for label, arr in rows_relative.items():
        ax.plot(radii_um, arr, "o-" if "dir" in label else "s--",
                linewidth=1.5, label=f"FEM {label}")
    ax.set_xscale("log")
    ax.set_xlabel("r [µm]")
    ax.set_ylabel("V_e(r) - V_e(r=180) [µV]")
    ax.set_title("Relative V_e (ref at farthest probe)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which="both")

    fig.suptitle("M1 IClamp — FEM V_e under two outer-wall BCs vs LSA", fontsize=11)
    fig.tight_layout()
    out = fig_dir / "m1_v_e_bc_comparison.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"\nfigure saved to {out}")


if __name__ == "__main__":
    main()
