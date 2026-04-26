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
    plot_spatial,
    plot_temporal,
    run_fem,
    run_neuron,
)


def run_one(scenario: CylinderScenario, fig_dir: Path, label: str):
    print(f"\n=== {label} ===")
    print(f"  τ_m = {scenario.tau_m_s * 1e3:.2f} ms; "
          f"I_inj = {scenario.I_inj_nA} nA at sec({scenario.inj_x_norm})")

    with tempfile.TemporaryDirectory(prefix=f"fem_{label}_") as tmp:
        print("  running FEM ...")
        fem_res = run_fem(scenario, work_dir=Path(tmp))
    print(f"  FEM done; V_m_xt_V shape: {fem_res.V_m_xt_V.shape}")

    print("  running NEURON ...")
    neu_res = run_neuron(scenario)
    print(f"  NEURON done; V_m_xt_V shape: {neu_res.V_m_xt_V.shape}")

    results = {"FEM": fem_res, "NEURON": neu_res}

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
        ),
        fig_dir, label="iclamp",
    )

    print(f"\nfigures saved to {fig_dir}")


if __name__ == "__main__":
    main()
