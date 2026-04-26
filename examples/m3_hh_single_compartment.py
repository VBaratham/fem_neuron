"""M3: HH single compartment — trigger an action potential and compare AP shape vs NEURON.

Setup:
- A short fat cylinder (L=20 µm, d=20 µm) approximating a single isopotential
  compartment (no spatial cable structure). λ ≫ L, so V_m is uniform.
- HH mechanism (Na, K, leak).
- Brief depolarizing IClamp (~0.5 nA) to trigger one or more APs.
- Compare V_m(t) at the center to NEURON's HH.

Note: cgx's HH uses Nernst potentials (E_Na, E_K computed from concentrations
each step) while NEURON's HH uses fixed E values. So we expect quantitative
differences but qualitatively similar AP shapes.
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
        L_um=20.0, diam_um=20.0,           # ~spherical: small isopotential compartment
        Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
        e_leak_mV=-65.0, v_init_mV=-65.0,  # HH rest is closer to -65 mV
        t_stop_ms=20.0, dt_ms=0.025,       # 800 steps, fine dt for AP
        sample_x_norm=(0.5,),               # center only
        I_inj_nA=0.5, inj_x_norm=0.5, inj_extent_norm=1.0,  # uniform whole-compartment injection
        n_lateral=8, n_axial_override=4,
        direct_solver=False,
        mechanism="hh",
    )

    print("Running NEURON HH ...")
    neu = run_neuron(scenario)
    print(f"  V_m_NEURON range: {neu.V_m_xt_V[0].min()*1e3:.2f} to {neu.V_m_xt_V[0].max()*1e3:.2f} mV")

    print("Running FEM HH ...")
    with tempfile.TemporaryDirectory(prefix="fem_hh_") as tmp:
        fem = run_fem(scenario, work_dir=Path(tmp))
    print(f"  V_m_FEM range: {fem.V_m_xt_V[0].min()*1e3:.2f} to {fem.V_m_xt_V[0].max()*1e3:.2f} mV")

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(neu.t_s * 1e3, neu.V_m_xt_V[0] * 1e3, "--", color="C1", label="NEURON HH", linewidth=1.5)
    ax.plot(fem.t_s * 1e3, fem.V_m_xt_V[0] * 1e3, "-", color="C0", label="FEM HH", linewidth=1.5)
    ax.set_xlabel("t [ms]")
    ax.set_ylabel("V_m at center [mV]")
    ax.set_title(f"M3 — HH single compartment AP, I_inj={scenario.I_inj_nA} nA")
    ax.legend(loc="best", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = fig_dir / "m3_hh_single_compartment.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"figure saved to {out}")


if __name__ == "__main__":
    main()
