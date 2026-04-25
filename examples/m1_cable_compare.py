"""M1 reproducible comparison: FEM (cgx KNP-EMI) vs NEURON, passive cylinder.

Generates two figures into `examples/figures/`:
  - m1_temporal.png — V_m(t) at sampled axial positions, FEM vs NEURON vs analytic
  - m1_spatial.png  — V_m(x) snapshots at a few timesteps

For M1 there's no current injection, so V_m(z) is uniform; this is a sanity
check on the recording and plotting machinery, not yet a cable-equation
test. Spatial validation (with an IClamp body source) lands next.
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np

from fem_neuron._validation import (
    CylinderScenario,
    SimResult,
    analytic_uniform_rc_decay,
    plot_spatial,
    plot_temporal,
    run_fem,
    run_neuron,
)


def main():
    fig_dir = Path(__file__).parent / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    scenario = CylinderScenario(
        L_um=200.0,
        diam_um=4.0,
        Rm_ohm_cm2=10_000.0,
        Cm_uF_cm2=1.0,
        Ra_ohm_cm=100.0,
        e_leak_mV=-70.0,
        v_init_mV=-65.0,
        t_stop_ms=30.0,
        dt_ms=1.0,
        sample_x_norm=(0.0, 0.25, 0.5, 0.75, 1.0),
    )

    print(f"τ_m = {scenario.tau_m_s * 1e3:.2f} ms")

    with tempfile.TemporaryDirectory(prefix="fem_m1_") as tmp:
        print("running FEM ...")
        fem_res = run_fem(scenario, work_dir=Path(tmp))
    print("  FEM trace shape:", fem_res.V_m_xt_V.shape)

    print("running NEURON ...")
    neu_res = run_neuron(scenario)
    print("  NEURON trace shape:", neu_res.V_m_xt_V.shape)

    # Analytic on a fine time grid
    t_analytic_s = np.linspace(0.0, scenario.t_stop_ms * 1e-3, 200)
    v_analytic = analytic_uniform_rc_decay(scenario, t_analytic_s)
    analytic_res = SimResult(
        label="analytic",
        t_s=t_analytic_s,
        x_um=fem_res.x_um.copy(),
        # uniform across x — broadcast
        V_m_xt_V=np.broadcast_to(v_analytic, (len(fem_res.x_um), len(t_analytic_s))).copy(),
    )

    results = {"FEM": fem_res, "NEURON": neu_res, "analytic": analytic_res}

    plot_temporal(
        results,
        title=f"V_m(t)  (passive, L={scenario.L_um}µm, d={scenario.diam_um}µm, V_init={scenario.v_init_mV}, E_leak={scenario.e_leak_mV})",
        e_leak_mV=scenario.e_leak_mV,
        out_path=fig_dir / "m1_temporal.png",
    )
    plot_spatial(
        results,
        snapshot_times_ms=[0.0, 5.0, 15.0, 30.0],
        title="V_m(x) snapshots — should be uniform (no current injection)",
        e_leak_mV=scenario.e_leak_mV,
        out_path=fig_dir / "m1_spatial.png",
    )
    print(f"figures saved to {fig_dir}")


if __name__ == "__main__":
    main()
