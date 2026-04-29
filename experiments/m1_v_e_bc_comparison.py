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
        fem_passive_imem_from_vm,
        line_source_potential,
        run_fem,
        run_neuron,
    )

    # Probes span r=6 to r=900 µm so we can see both the near-field
    # (where LSA underestimates) and the far field (where LSA should
    # match a properly-large-box FEM).
    radii_um = np.geomspace(6.0, 900.0, 14)
    probes = tuple((float(r), 0.0, -300.0) for r in radii_um)

    base_kwargs = dict(
        L_um=1000.0, diam_um=10.0,
        Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
        e_leak_mV=-70.0, v_init_mV=-70.0,
        t_stop_ms=30.0, dt_ms=0.5,
        sample_x_norm=(0.0, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0),
        I_inj_nA=0.5, inj_x_norm=0.0, inj_extent_norm=0.10,
        # Graded mesh with pad=1000 µm: box is 2.0 × 2.0 × 3.0 mm so the
        # outer wall is well outside the cable's near-field. Membrane
        # cells ~1.5 µm; outer cells ~80 µm; grade over 300 µm.
        ecs_pad_um=1000.0,
        use_graded_mesh=True,
        graded_h_membrane_um=1.5,
        graded_h_outer_um=80.0,
        graded_grade_distance_um=300.0,
        direct_solver=False,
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
    lsa_fem_rows = {}      # LSA computed from FEM-derived per-segment i_mem
    for label, bc in [("dirichlet (patched)", "dirichlet"), ("pin_ecs", "pin_ecs")]:
        print(f"\nRunning FEM with outer_wall_bc={bc!r} ...")
        with tempfile.TemporaryDirectory(prefix=f"fem_{bc}_") as tmp:
            scen = CylinderScenario(**base_kwargs, outer_wall_bc=bc)
            fem = run_fem(scen, work_dir=Path(tmp))
        V_e_fem_uV = fem.extra["V_e_probe_xt_V"][:, -1] * 1e6
        rows[label] = V_e_fem_uV
        v_m_inj = fem.V_m_xt_V[0, -1] * 1e3

        # LSA on FEM-derived i_mem (passive scenarios only)
        fem_imem = fem_passive_imem_from_vm(
            L_um=scen.L_um, radius_um=scen.radius_um,
            g_leak_S_per_m2=scen.g_leak_S_per_m2,
            e_leak_mV=scen.e_leak_mV,
            Cm_F_per_m2=scen.C_M_F_per_m2,
            V_m_xt_V=fem.V_m_xt_V, sample_x_um=fem.x_um,
            t_s=fem.t_s, n_seg=50,
        )
        V_e_lsa_fem_uV = line_source_potential(
            probes_arr, fem_imem.p1_um, fem_imem.p2_um, fem_imem.imem_st,
            sigma_S_per_m=cgx_sigma_e_S_per_m(), r_min_um=1.0,
        )[:, -1] * 1e6
        lsa_fem_rows[label] = V_e_lsa_fem_uV

        print(f"  V_m at sec(0) = {v_m_inj:.2f} mV")
        print(f"  FEM phi_e at probes: min={V_e_fem_uV.min():.2f}, "
              f"max={V_e_fem_uV.max():.2f}, mean={V_e_fem_uV.mean():.2f} µV")
        print(f"  LSA on FEM i_mem at probes: min={V_e_lsa_fem_uV.min():.3f}, "
              f"max={V_e_lsa_fem_uV.max():.3f}, mean={V_e_lsa_fem_uV.mean():.3f} µV")

    # Tabulate
    print()
    hdr = f"  {'r [µm]':>8s}  {'LSA(NEU)':>9s}  {'LSA(FEM_dir)':>13s}  {'LSA(FEM_pin)':>13s}  {'FEM dir':>9s}  {'FEM pin':>9s}"
    print(hdr)
    for i, r in enumerate(radii_um):
        print(f"  {r:8.1f}  {V_e_lsa_uV[i]:9.3f}  "
              f"{lsa_fem_rows['dirichlet (patched)'][i]:13.3f}  "
              f"{lsa_fem_rows['pin_ecs'][i]:13.3f}  "
              f"{rows['dirichlet (patched)'][i]:9.3f}  "
              f"{rows['pin_ecs'][i]:9.3f}")

    # For pin_ecs the absolute value has an arbitrary gauge offset; subtract
    # the value at the farthest probe to get a reference-corrected version.
    # Same correction for LSA (so the relative-decay curves overlay cleanly).
    rows_relative = {
        label: arr - arr[-1] for label, arr in rows.items()
    }
    V_e_lsa_relative = V_e_lsa_uV - V_e_lsa_uV[-1]
    lsa_fem_relative = {
        label: arr - arr[-1] for label, arr in lsa_fem_rows.items()
    }

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.loglog(radii_um, np.abs(V_e_lsa_uV), "x:", color="C1", linewidth=1.4,
              label="LSA on NEURON i_mem")
    for bc_label, arr in lsa_fem_rows.items():
        ax.loglog(radii_um, np.abs(arr), "+:", linewidth=1.0, alpha=0.7,
                  label=f"LSA on FEM i_mem [{bc_label}]")
    for bc_label, arr in rows.items():
        ax.loglog(radii_um, np.abs(arr), "o-" if "dir" in bc_label else "s--",
                  linewidth=1.5, label=f"FEM-direct [{bc_label}]")
    ax.set_xlabel("r [µm]")
    ax.set_ylabel("|V_e| [µV]")
    ax.set_title("Absolute V_e(r) at z=-300 µm")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")

    ax = axes[1]
    ax.plot(radii_um, V_e_lsa_relative, "x:", color="C1", linewidth=1.4,
            label="LSA on NEURON i_mem")
    for bc_label, arr in lsa_fem_rows.items():
        rel = arr - arr[-1]
        ax.plot(radii_um, rel, "+:", linewidth=1.0, alpha=0.7,
                label=f"LSA on FEM i_mem [{bc_label}]")
    for bc_label, arr in rows_relative.items():
        ax.plot(radii_um, arr, "o-" if "dir" in bc_label else "s--",
                linewidth=1.5, label=f"FEM-direct [{bc_label}]")
    ax.set_xscale("log")
    ax.set_xlabel("r [µm]")
    ax.set_ylabel("V_e(r) - V_e(r=180) [µV]")
    ax.set_title("Relative V_e (ref at farthest probe)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")

    fig.suptitle("M1 IClamp — FEM V_e under two outer-wall BCs vs LSA", fontsize=11)
    fig.tight_layout()
    out = fig_dir / "m1_v_e_bc_comparison.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"\nfigure saved to {out}")


if __name__ == "__main__":
    main()
