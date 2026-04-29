"""M1 reproducible comparison: FEM (cgx KNP-EMI) vs NEURON, passive cylinder.

Generates four figures into `examples/figures/`:
  - m1_relax_temporal.png — V_m(t), no IClamp, uniform relaxation
  - m1_relax_spatial.png  — V_m(x), no IClamp (should be flat)
  - m1_iclamp_temporal.png — V_m(t), with IClamp at sec(0.0)
  - m1_iclamp_spatial.png  — V_m(x), with IClamp; this is the cable-equation
                              shape we want to validate against analytic + NEURON.

The IClamp case is the headline diagnostic: at steady state, V_m(x)
should match the closed-form sealed-cylinder formula
`V(x) = R_∞ I₀ cosh((L−x)/λ) / sinh(L/λ)` (offset by E_leak), and FEM
should agree with NEURON to within the FEM mesh resolution.
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np

from fem_neuron._validation import (
    CylinderScenario,
    SimResult,
    analytic_iclamp_steady_state_mV,
    analytic_uniform_rc_decay,
    fem_passive_imem_from_vm,
    cgx_sigma_e_S_per_m,
    line_source_potential,
    plot_spatial,
    plot_temporal,
    run_fem,
    run_neuron,
)


def run_one(scenario: CylinderScenario, fig_dir: Path, label: str,
            run_lsa: bool = False):
    print(f"\n=== {label} ===")
    print(f"  τ_m = {scenario.tau_m_s * 1e3:.2f} ms; "
          f"I_inj = {scenario.I_inj_nA} nA at sec({scenario.inj_x_norm})")

    with tempfile.TemporaryDirectory(prefix=f"fem_{label}_") as tmp:
        print("  running FEM ...")
        fem_res = run_fem(scenario, work_dir=Path(tmp))
    print(f"  FEM done; V_m_xt_V shape: {fem_res.V_m_xt_V.shape}")

    print("  running NEURON ...")
    neu_res = run_neuron(scenario, record_imem=run_lsa)
    print(f"  NEURON done; V_m_xt_V shape: {neu_res.V_m_xt_V.shape}")

    results = {"FEM": fem_res, "NEURON": neu_res}

    if run_lsa and scenario.probe_positions_um:
        _plot_v_e_lsa_comparison(scenario, fem_res, neu_res, fig_dir, label)

    if scenario.I_inj_nA == 0.0:
        # Analytic uniform RC decay — only valid when there's no spatial gradient.
        t_a = np.linspace(0.0, scenario.t_stop_ms * 1e-3, 200)
        v_a = analytic_uniform_rc_decay(scenario, t_a)
        results["analytic"] = SimResult(
            label="analytic",
            t_s=t_a,
            x_um=fem_res.x_um.copy(),
            V_m_xt_V=np.broadcast_to(v_a, (len(fem_res.x_um), len(t_a))).copy(),
        )

    plot_temporal(
        results,
        title=f"V_m(t)  [{label}]  L={scenario.L_um}µm, d={scenario.diam_um}µm, "
              f"V_init={scenario.v_init_mV:g}, E_leak={scenario.e_leak_mV:g}, "
              f"I_inj={scenario.I_inj_nA:g}nA",
        e_leak_mV=scenario.e_leak_mV,
        out_path=fig_dir / f"m1_{label}_temporal.png",
    )
    plot_spatial(
        results,
        snapshot_times_ms=[0.0, 5.0, 15.0, scenario.t_stop_ms],
        title=f"V_m(x) snapshots — {label}",
        e_leak_mV=scenario.e_leak_mV,
        out_path=fig_dir / f"m1_{label}_spatial.png",
    )

    # If IClamp, also plot a focused steady-state V_m(x) panel against analytic.
    if scenario.I_inj_nA != 0.0:
        v_steady = analytic_iclamp_steady_state_mV(scenario)
        if v_steady is not None:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(fem_res.x_um, fem_res.V_m_xt_V[:, -1] * 1e3,
                    "o-", label="FEM (final)", linewidth=1.6)
            ax.plot(neu_res.x_um, neu_res.V_m_xt_V[:, -1] * 1e3,
                    "s--", label="NEURON (final)", linewidth=1.4)
            ax.plot(fem_res.x_um, v_steady,
                    "x:", label="analytic (steady-state)",
                    linewidth=1.4, color="C2")
            ax.axhline(scenario.e_leak_mV, color="k", linestyle=":",
                       linewidth=0.6, alpha=0.5, label="E_leak")
            ax.set_xlabel("x along cable [µm]")
            ax.set_ylabel("V_m [mV]")
            ax.set_title(f"V_m(x) at t={scenario.t_stop_ms} ms with IClamp at sec(0)  "
                         f"(I_inj={scenario.I_inj_nA} nA)")
            ax.legend()
            ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(fig_dir / f"m1_{label}_steady_state.png",
                        dpi=130, bbox_inches="tight")


def _plot_v_e_lsa_comparison(scenario, fem_res, neu_res, fig_dir: Path, label: str):
    """Plot V_e(t) at probe positions: FEM (direct 3D solve) vs LSA on NEURON
    i_membrane vs LSA on FEM-derived i_membrane.

    The three curves let us decompose the V_e prediction error:
      - FEM_direct minus LSA(NEURON_imem) is the *total* difference between
        the 3D FEM and the LSA reference baseline.
      - LSA(FEM_imem) minus LSA(NEURON_imem) attributes the difference to
        a discrepancy in the membrane currents themselves.
      - FEM_direct minus LSA(FEM_imem) attributes the rest to LSA's
        infinite-homogeneous-medium assumption (vs the FEM's structured ECS).
    """
    import matplotlib.pyplot as plt

    probes = np.asarray(scenario.probe_positions_um)
    n_probes = probes.shape[0]
    t_ms = fem_res.t_s * 1e3

    # FEM V_e at probes (direct 3D solve, snapped to nearest in-mesh DOF)
    V_e_fem_direct_PT = fem_res.extra["V_e_probe_xt_V"]            # (P, T) volts
    probes_actual = fem_res.extra["probe_positions_um_actual"]

    # LSA on NEURON i_membrane
    neu_imem = neu_res.extra["imem_recording"]
    V_e_lsa_neuron_PT = line_source_potential(
        probes, neu_imem.p1_um, neu_imem.p2_um, neu_imem.imem_st,
        sigma_S_per_m=cgx_sigma_e_S_per_m(), r_min_um=1.0,
    )
    # NEURON's t grid may differ from FEM's; resample LSA traces to FEM t.
    V_e_lsa_neuron_resamp = np.zeros((n_probes, len(t_ms)))
    for p in range(n_probes):
        V_e_lsa_neuron_resamp[p] = np.interp(t_ms, neu_imem.t_ms, V_e_lsa_neuron_PT[p])

    # LSA on FEM-derived i_membrane (passive only)
    V_e_lsa_femimem_PT = None
    if scenario.mechanism == "passive":
        fem_imem = fem_passive_imem_from_vm(
            L_um=scenario.L_um,
            radius_um=scenario.radius_um,
            g_leak_S_per_m2=scenario.g_leak_S_per_m2,
            e_leak_mV=scenario.e_leak_mV,
            Cm_F_per_m2=scenario.C_M_F_per_m2,
            V_m_xt_V=fem_res.V_m_xt_V,
            sample_x_um=fem_res.x_um,
            t_s=fem_res.t_s,
            n_seg=50,
            include_capacitive=True,
        )
        V_e_lsa_femimem_PT = line_source_potential(
            probes, fem_imem.p1_um, fem_imem.p2_um, fem_imem.imem_st,
            sigma_S_per_m=cgx_sigma_e_S_per_m(), r_min_um=1.0,
        )

    # Plot
    fig, axes = plt.subplots(n_probes, 1, figsize=(8, 2.5 * n_probes), sharex=True)
    if n_probes == 1:
        axes = [axes]
    for p in range(n_probes):
        ax = axes[p]
        x_um, y_um, z_um = probes[p]
        x_act, y_act, z_act = probes_actual[p]
        ax.plot(t_ms, V_e_fem_direct_PT[p] * 1e6, "-", color="C0", linewidth=1.6,
                label="FEM (direct 3D V_e)")
        ax.plot(t_ms, V_e_lsa_neuron_resamp[p] * 1e6, "--", color="C1", linewidth=1.4,
                label="LSA on NEURON i_mem")
        if V_e_lsa_femimem_PT is not None:
            ax.plot(t_ms, V_e_lsa_femimem_PT[p] * 1e6, ":", color="C2", linewidth=1.4,
                    label="LSA on FEM i_mem")
        ax.set_ylabel("V_e [µV]")
        ax.set_title(
            f"probe ({x_um:.0f}, {y_um:.0f}, {z_um:.0f}) µm  "
            f"[snapped to ({x_act:.1f}, {y_act:.1f}, {z_act:.1f})]"
        )
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("t [ms]")
    fig.suptitle(f"V_e at probes: FEM vs LSA  [{label}]", fontsize=11)
    fig.tight_layout()
    out = fig_dir / f"m1_{label}_v_e_lsa.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"  V_e LSA comparison saved to {out}")


def main():
    fig_dir = Path(__file__).parent / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # ---- Case A: relaxation (no IClamp) ----
    run_one(
        CylinderScenario(
            L_um=200.0, diam_um=4.0,
            Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
            e_leak_mV=-70.0, v_init_mV=-65.0,
            t_stop_ms=30.0, dt_ms=1.0,
            sample_x_norm=(0.0, 0.25, 0.5, 0.75, 1.0),
        ),
        fig_dir, label="relax",
    )

    # ---- Case B: IClamp at sec(0), steady-state cable ----
    # Thick cylinder (d=10 µm) so the lateral mesh resolution (~2.2 µm cells)
    # is small compared to radius (5 µm). Smaller dt to suppress per-step
    # ringing from the localized strong source. Wider injection region (0.1 L)
    # so the per-cell source magnitude is smaller (less local stiffness).
    # Probes for V_e LSA comparison: along x at perpendicular distances of
    # 10, 25, 40 µm at z=0 (the cable midpoint, far from the IClamp at z=-L/2
    # so the V_e has propagated). Increased ecs_pad to 50 µm so all probes
    # sit comfortably inside the FEM domain (cylinder radius=5 + pad=50 →
    # box half-width ~55 µm).
    run_one(
        CylinderScenario(
            L_um=1000.0, diam_um=10.0,
            Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
            e_leak_mV=-70.0, v_init_mV=-70.0,
            t_stop_ms=60.0, dt_ms=0.25,
            sample_x_norm=(0.0, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0),
            I_inj_nA=0.5, inj_x_norm=0.0, inj_extent_norm=0.10,
            n_lateral=10,                      # back to baseline (refinement didn't help)
            direct_solver=False,               # iterative — should be much faster
            ecs_pad_um=50.0,
            probe_positions_um=(
                (10.0, 0.0, 0.0),
                (25.0, 0.0, 0.0),
                (40.0, 0.0, 0.0),
            ),
        ),
        fig_dir, label="iclamp", run_lsa=True,
    )

    print(f"\nfigures saved to {fig_dir}")


if __name__ == "__main__":
    main()
