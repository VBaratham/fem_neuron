"""Charge-balance diagnostic: how much of I_inj is going into bulk
concentration changes vs flowing out through the membrane?

If ⟨V_m⟩ × g_leak × A < I_inj, the missing current is being absorbed by
the slow Nernst-Planck dynamics in the bulk: dQ_bulk/dt = F * Σ z_k * d⟨c_k⟩/dt.

This diagnostic computes that ratio and shows it as a function of time.
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np

from fem_neuron._validation import CylinderScenario, run_fem


F_const = 96485.0  # C/mol
z = {"Na": +1, "K": +1, "Cl": -1}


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

    # ICS volume (m³)
    radius_um = scenario.diam_um / 2
    V_ICS_m3 = np.pi * (radius_um * 1e-6) ** 2 * (scenario.L_um * 1e-6)
    print(f"ICS volume: {V_ICS_m3 * 1e18:.2f} µm³")

    # Membrane area + total leak conductance (NEURON-equivalent)
    A_membrane_m2 = np.pi * (scenario.diam_um * 1e-6) * (scenario.L_um * 1e-6)
    G_leak_S = scenario.g_leak_S_per_m2 * A_membrane_m2
    print(f"Membrane area: {A_membrane_m2 * 1e12:.0f} µm²; G_leak = {G_leak_S * 1e9:.2f} nS")

    print("Running FEM ...")
    with tempfile.TemporaryDirectory(prefix="fem_charge_") as tmp:
        fem = run_fem(scenario, work_dir=Path(tmp))

    t_s = fem.t_s
    t_ms = t_s * 1e3
    ions = fem.extra["ion_names"]
    c_avg = fem.extra["c_i_avg_kt"]  # (n_ions, n_t), mol/m³

    # Compute charge density in ICS bulk over time: F * Σ z_k * ⟨c_k⟩_ICS
    rho_avg_C_per_m3 = np.zeros_like(t_s)
    for k, name in enumerate(ions):
        rho_avg_C_per_m3 += F_const * z[name] * c_avg[k]

    # Total charge in ICS bulk
    Q_bulk_C = rho_avg_C_per_m3 * V_ICS_m3
    Q_bulk_initial_C = Q_bulk_C[0]
    dQ_bulk = Q_bulk_C - Q_bulk_initial_C  # change in bulk charge from t=0
    # dQ/dt by finite differences
    dQ_dt = np.gradient(Q_bulk_C, t_s)  # A

    # ⟨V_m⟩ over the cable -> total membrane current
    v_m_xt = fem.V_m_xt_V                                 # (n_x, n_t), V
    v_m_minus_eleak = v_m_xt - scenario.e_leak_V          # V relative to E_leak
    # Average over the sample positions (rough: assumes evenly distributed)
    v_m_avg_t = v_m_minus_eleak.mean(axis=0)              # (n_t,)
    I_membrane_t = scenario.g_leak_S_per_m2 * A_membrane_m2 * v_m_avg_t  # A

    I_inj = scenario.I_inj_nA * 1e-9                      # A

    # ---- Per-ion d⟨c⟩/dt ----
    print()
    print(f"{'ion':>4s} {'z':>3s} {'⟨c⟩_0':>10s} {'⟨c⟩_final':>12s} {'Δ⟨c⟩':>10s} "
          f"{'F·z·Δ⟨c⟩·V':>14s}")
    print(f"{'':>4s} {'':>3s} {'mol/m³':>10s} {'mol/m³':>12s} {'mol/m³':>10s} {'C':>14s}")
    print("-" * 70)
    for k, name in enumerate(ions):
        c0 = c_avg[k, 0]
        c1 = c_avg[k, -1]
        dc = c1 - c0
        dQ_k = F_const * z[name] * dc * V_ICS_m3
        print(f"{name:>4s} {z[name]:>+3d} {c0:>10.4f} {c1:>12.4f} {dc:>+10.4e} {dQ_k:>+14.3e}")

    # ---- Headline numbers ----
    print()
    print("=" * 72)
    print(f"I_inj                              = {I_inj * 1e9:>8.4f} nA")
    print(f"I_membrane (final, from ⟨V_m⟩)     = {I_membrane_t[-1] * 1e9:>8.4f} nA "
          f"({I_membrane_t[-1] / I_inj * 100:.1f}% of I_inj)")
    print(f"dQ/dt (final, via d⟨c⟩/dt × V_ICS) = {dQ_dt[-1] * 1e9:>8.4f} nA "
          f"({dQ_dt[-1] / I_inj * 100:.1f}% of I_inj)")
    print(f"Sum (membrane + bulk dQ/dt)        = {(I_membrane_t[-1] + dQ_dt[-1]) * 1e9:>8.4f} nA "
          f"(should be ~I_inj if conservation holds)")
    print(f"Total injected charge over 50 ms   = {I_inj * scenario.t_stop_ms*1e-3 * 1e9:>8.4f} nC")
    print(f"Total dQ_bulk over 50 ms           = {dQ_bulk[-1] * 1e9:>8.4f} nC "
          f"({dQ_bulk[-1] / (I_inj * scenario.t_stop_ms*1e-3) * 100:.1f}% of injected)")
    print()

    # ---- Plot ----
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)

    ax = axes[0]
    ax.plot(t_ms, I_membrane_t * 1e9, "o-", label="I_membrane (from <V_m>)", linewidth=1.5)
    ax.plot(t_ms, dQ_dt * 1e9, "s-", label="dQ_bulk/dt (concentration changes)", linewidth=1.5)
    ax.plot(t_ms, (I_membrane_t + dQ_dt) * 1e9, "^--",
            label="sum (should ≈ I_inj)", linewidth=1.2)
    ax.axhline(I_inj * 1e9, color="k", linestyle=":", alpha=0.5, label=f"I_inj = {I_inj*1e9:.2f} nA")
    ax.set_ylabel("Current [nA]")
    ax.set_title("Charge balance: where does the injected current go?")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[1]
    for k, name in enumerate(ions):
        dc = c_avg[k] - c_avg[k, 0]
        ax.plot(t_ms, dc, "-", label=f"Δ<c_{name}_i> (z={z[name]:+d})", linewidth=1.5)
    ax.set_xlabel("t [ms]")
    ax.set_ylabel("ΔC [mol/m³]")
    ax.set_title("Volume-averaged ICS concentration changes vs time")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)
    ax.axhline(0, color="k", linestyle=":", alpha=0.3)

    fig.tight_layout()
    out = fig_dir / "m1_charge_balance.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"figure saved to {out}")


if __name__ == "__main__":
    main()
