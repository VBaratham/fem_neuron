"""Diagnostic: read out phi_e at the sampled membrane DOFs to test the
'V_e at membrane is non-zero' hypothesis for the FEM-vs-NEURON V_m gap.

If FEM V_m = -58 mV and NEURON V_m = -52 mV, the cable-equation
explanation predicts phi_e at the membrane is ~+6 mV (since V_m =
phi_i - phi_e in FEM, but phi_e = 0 in cable). Observe directly.

Single short scenario, iterative solver, ~5-10 min.
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np

from fem_neuron._validation import CylinderScenario, run_fem, run_neuron


def main():
    fig_dir = Path(__file__).parent / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    scenario = CylinderScenario(
        L_um=1000.0, diam_um=10.0,
        Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
        e_leak_mV=-70.0, v_init_mV=-70.0,
        t_stop_ms=50.0, dt_ms=0.5,
        sample_x_norm=(0.0, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0),
        I_inj_nA=0.5, inj_x_norm=0.0, inj_extent_norm=0.10,
        n_lateral=10,
        direct_solver=False,
    )

    print("Running FEM ...")
    with tempfile.TemporaryDirectory(prefix="fem_phi_e_") as tmp:
        fem = run_fem(scenario, work_dir=Path(tmp))
    print("Running NEURON ...")
    neu = run_neuron(scenario)

    # Final-time slice
    phi_i = fem.extra["phi_i_xt_V"][:, -1] * 1e3  # mV
    phi_e = fem.extra["phi_e_xt_V"][:, -1] * 1e3
    v_m_fem = fem.V_m_xt_V[:, -1] * 1e3
    v_m_neu = neu.V_m_xt_V[:, -1] * 1e3

    print()
    print(f"{'x_um':>8s} {'phi_i':>10s} {'phi_e':>10s} {'V_m FEM':>10s} {'V_m NEU':>10s} {'gap':>10s}")
    print(f"{'':>8s} {'(mV)':>10s} {'(mV)':>10s} {'(mV)':>10s} {'(mV)':>10s} {'(mV)':>10s}")
    print("-" * 60)
    for i, x in enumerate(fem.x_um):
        gap = v_m_neu[i] - v_m_fem[i]
        print(f"{x:8.1f} {phi_i[i]:10.3f} {phi_e[i]:10.3f} "
              f"{v_m_fem[i]:10.3f} {v_m_neu[i]:10.3f} {gap:10.3f}")

    print()
    print("Hypothesis: gap ≈ phi_e (since V_m_NEU corresponds to assuming phi_e = 0).")
    print(f"Mean gap: {np.mean(v_m_neu - v_m_fem):.3f} mV")
    print(f"Mean phi_e (at membrane DOFs, mV): {phi_e.mean():.3f}")
    print(f"Match? {abs(np.mean(v_m_neu - v_m_fem) - phi_e.mean()):.3f} mV residual")

    # Plot
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    ax = axes[0]
    ax.plot(fem.x_um, v_m_fem, "o-", label="FEM V_m = phi_i - phi_e", linewidth=1.6)
    ax.plot(fem.x_um, v_m_neu, "s--", label="NEURON V_m (cable, phi_e=0)", linewidth=1.4)
    ax.plot(fem.x_um, phi_i, "x-", label="FEM phi_i", color="C2", linewidth=1.2)
    ax.plot(fem.x_um, phi_e, "^-", label="FEM phi_e (×10 for visibility?)", color="C3", linewidth=1.2)
    ax.axhline(scenario.e_leak_mV, color="k", linestyle=":", linewidth=0.6, alpha=0.5, label="E_leak")
    ax.set_ylabel("Potential [mV]")
    ax.set_title("phi_e diagnostic: is V_m_FEM smaller because phi_e ≠ 0?")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(fem.x_um, v_m_neu - v_m_fem, "o-", color="purple",
            label="V_m_NEURON - V_m_FEM (the gap)", linewidth=1.6)
    ax.plot(fem.x_um, phi_e, "^--", color="C3",
            label="phi_e_FEM (predicted gap if hypothesis correct)", linewidth=1.4)
    ax.axhline(0, color="k", linestyle=":", linewidth=0.6, alpha=0.5)
    ax.set_xlabel("x along cable [µm]")
    ax.set_ylabel("[mV]")
    ax.set_title("If hypothesis right, blue (gap) should overlay orange (phi_e)")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out = fig_dir / "m1_phi_e_diagnostic.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"\nfigure saved to {out}")


if __name__ == "__main__":
    main()
