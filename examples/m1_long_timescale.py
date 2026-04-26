"""Long-timescale test: does V_m_FEM drift toward V_m_NEURON as concentrations equilibrate?

If the FEM-vs-cable V_m gap is from slow Nernst-Planck dynamics (concentrations
not yet at steady state), then on long timescales (>>τ_m) we should see
V_m drift. If V_m stays flat, the gap is structural and doesn't depend on
concentration evolution.

t_stop = 2000 ms = 200 τ_m. dt = 2 ms (coarser than baseline since we
care about long-time behavior, not transient spike accuracy).
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np

from fem_neuron._validation import CylinderScenario, run_fem


def main():
    fig_dir = Path(__file__).parent / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    scenario = CylinderScenario(
        L_um=1000.0, diam_um=10.0,
        Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
        e_leak_mV=-70.0, v_init_mV=-70.0,
        t_stop_ms=2000.0, dt_ms=2.0,        # 200 τ_m
        sample_x_norm=(0.0, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0),
        I_inj_nA=0.5, inj_x_norm=0.0, inj_extent_norm=0.10,
        n_lateral=10,
        direct_solver=False,
    )

    print(f"Running FEM, t_stop={scenario.t_stop_ms} ms ...")
    with tempfile.TemporaryDirectory(prefix="fem_long_") as tmp:
        fem = run_fem(scenario, work_dir=Path(tmp))

    t_ms = fem.t_s * 1e3
    v_inj_mV = fem.V_m_xt_V[0, :] * 1e3            # at x=0
    c_avg_kt = fem.extra["c_i_avg_kt"]             # (n_ions, n_t)
    ions = fem.extra["ion_names"]

    # Plot V_m and per-ion ICS concentration drift over time
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)

    ax = axes[0]
    ax.plot(t_ms, v_inj_mV, "-", color="C0", label="FEM V_m at injection")
    ax.axhline(-52.14, color="C1", linestyle="--", linewidth=1.0,
               label="NEURON V_m at injection (cable)")
    ax.axhline(-70, color="k", linestyle=":", alpha=0.5, label="E_leak")
    ax.set_ylabel("V_m at injection [mV]")
    ax.set_title(f"V_m drift over {scenario.t_stop_ms} ms — does it approach NEURON?")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[1]
    for k, name in enumerate(ions):
        dc = c_avg_kt[k] - c_avg_kt[k, 0]
        ax.plot(t_ms, dc, "-", label=f"Δ⟨c_{name}_i⟩")
    ax.axhline(0, color="k", linestyle=":", alpha=0.3)
    ax.set_xlabel("t [ms]")
    ax.set_ylabel("Δ⟨c⟩ [mol/m³]")
    ax.set_title("Volume-averaged ICS concentration changes")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out = fig_dir / "m1_long_timescale.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"figure saved to {out}")
    print(f"V_m at t=0: {v_inj_mV[0]:.3f} mV")
    print(f"V_m at t={scenario.t_stop_ms} ms: {v_inj_mV[-1]:.3f} mV")
    print(f"V_m at midpoint (t={scenario.t_stop_ms/2} ms): {v_inj_mV[len(v_inj_mV)//2]:.3f} mV")


if __name__ == "__main__":
    main()
