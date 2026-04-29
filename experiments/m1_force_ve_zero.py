"""Diagnostic: force phi_e=0 directly on the membrane (Dirichlet BC).

If FEM V_m at the injection point recovers ~-52 mV (NEURON's value) when
we pin phi_e=0 directly at the membrane, the systematic ~6 mV gap is
fully explained by ECS axial conduction — current crossing the membrane
in our 3D FEM doesn't disappear (as in NEURON's cable assumption); it
travels axially through ECS, effectively reducing axial input resistance.

Single short scenario, iterative solver, ~5-10 min. Compares against
the unpinned baseline.
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np

from fem_neuron._validation import CylinderScenario, run_fem, run_neuron


def main():
    fig_dir = Path(__file__).parent / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    base = dict(
        L_um=1000.0, diam_um=10.0,
        Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
        e_leak_mV=-70.0, v_init_mV=-70.0,
        t_stop_ms=50.0, dt_ms=0.5,
        sample_x_norm=(0.0, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0),
        I_inj_nA=0.5, inj_x_norm=0.0, inj_extent_norm=0.10,
        n_lateral=10,
        direct_solver=False,
    )

    print("Running NEURON (cable reference) ...")
    neu = run_neuron(CylinderScenario(**base))

    print("\nRunning FEM with default BCs (phi_e free at membrane) ...")
    with tempfile.TemporaryDirectory(prefix="fem_default_") as tmp:
        fem_default = run_fem(CylinderScenario(**base), work_dir=Path(tmp))

    print("\nRunning FEM with phi_e=0 pinned at membrane ...")
    with tempfile.TemporaryDirectory(prefix="fem_pinned_") as tmp:
        fem_pinned = run_fem(
            CylinderScenario(**base, force_v_e_zero_at_membrane=True),
            work_dir=Path(tmp),
        )

    # ---- summary ----
    v_neu = neu.V_m_xt_V[:, -1] * 1e3
    v_def = fem_default.V_m_xt_V[:, -1] * 1e3
    v_pin = fem_pinned.V_m_xt_V[:, -1] * 1e3
    phi_e_def = fem_default.extra["phi_e_xt_V"][:, -1] * 1e3
    phi_e_pin = fem_pinned.extra["phi_e_xt_V"][:, -1] * 1e3

    print()
    print(f"{'x_um':>8s} {'NEU V_m':>10s} {'FEM dflt':>10s} {'FEM pin':>10s} "
          f"{'phi_e dflt':>12s} {'phi_e pin':>12s}")
    print("-" * 70)
    for i, x in enumerate(fem_default.x_um):
        print(f"{x:8.1f} {v_neu[i]:10.3f} {v_def[i]:10.3f} {v_pin[i]:10.3f} "
              f"{phi_e_def[i]:12.4f} {phi_e_pin[i]:12.4f}")

    print()
    print(f"Mean V_m gap (NEURON - FEM default): {(v_neu - v_def).mean():.3f} mV")
    print(f"Mean V_m gap (NEURON - FEM pinned):  {(v_neu - v_pin).mean():.3f} mV")
    print(f"Recovery: {(1 - abs(v_neu - v_pin).mean() / abs(v_neu - v_def).mean()) * 100:.1f}% of the gap closed")

    # ---- plot ----
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(fem_default.x_um, v_neu, "s--", color="C1", label="NEURON V_m (cable)", linewidth=1.6)
    ax.plot(fem_default.x_um, v_def, "o-", color="C0",
            label="FEM V_m (default: phi_e free at membrane)", linewidth=1.5)
    ax.plot(fem_default.x_um, v_pin, "^-", color="C2",
            label="FEM V_m (pinned: phi_e=0 at membrane)", linewidth=1.5)
    ax.axhline(-70, color="k", linestyle=":", linewidth=0.6, alpha=0.5, label="E_leak")
    ax.set_xlabel("x along cable [µm]")
    ax.set_ylabel("V_m at t=50 ms [mV]")
    ax.set_title("Forcing V_e=0 at membrane: does FEM recover NEURON's cable result?")
    ax.legend(loc="best", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = fig_dir / "m1_force_ve_zero.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"\nfigure saved to {out}")


if __name__ == "__main__":
    main()
