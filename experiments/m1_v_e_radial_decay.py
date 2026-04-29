"""V_e(r) radial decay: FEM vs LSA at z=-300 µm, r from 6 to 180 µm.

One FEM run at pad=200 µm (so the wall is far enough that the values
plateau, per m1_v_e_pad_trend.py). Probes at logarithmically-spaced
radial distances from just outside the membrane (r=6) to deep ECS
(r=180). Plots three V_e(r) curves on log-log axes:
  - FEM-direct (3D Laplace solve)
  - LSA on NEURON i_membrane (infinite-medium reference)
  - LSA on FEM-derived i_membrane

Expected: at small r (near membrane), FEM ≫ LSA — line-source
approximation under-predicts near-field V_e. At large r, the two
should converge. The crossover distance is the practical answer to
"how far away does LSA become safe?"
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np

from fem_neuron._validation import (
    CylinderScenario,
    fem_passive_imem_from_vm,
    cgx_sigma_e_S_per_m,
    line_source_potential,
    run_fem,
    run_neuron,
)


def main():
    fig_dir = Path(__file__).parent / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 12 probes on a log-spaced radial grid, all at z = -300 µm (200 µm
    # from injection, on the membrane-near side of the cable midpoint).
    radii_um = np.geomspace(6.0, 180.0, 12)
    probes = tuple((float(r), 0.0, -300.0) for r in radii_um)

    scenario = CylinderScenario(
        L_um=1000.0, diam_um=10.0,
        Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
        e_leak_mV=-70.0, v_init_mV=-70.0,
        t_stop_ms=30.0, dt_ms=0.5,
        sample_x_norm=(0.0, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0),
        I_inj_nA=0.5, inj_x_norm=0.0, inj_extent_norm=0.10,
        n_lateral=41, ecs_pad_um=200.0, direct_solver=False,
        probe_positions_um=probes,
    )

    print("Running NEURON ...")
    neu = run_neuron(scenario, record_imem=True)
    neu_imem = neu.extra["imem_recording"]

    print("Running FEM (pad=200) ...")
    with tempfile.TemporaryDirectory(prefix="fem_radial_") as tmp:
        fem = run_fem(scenario, work_dir=Path(tmp))

    probes_arr = np.asarray(probes)
    V_e_fem_direct_uV = fem.extra["V_e_probe_xt_V"][:, -1] * 1e6        # final time
    V_e_lsa_neuron_uV = line_source_potential(
        probes_arr, neu_imem.p1_um, neu_imem.p2_um, neu_imem.imem_st,
        sigma_S_per_m=cgx_sigma_e_S_per_m(), r_min_um=1.0,
    )[:, -1] * 1e6

    fem_imem = fem_passive_imem_from_vm(
        L_um=scenario.L_um, radius_um=scenario.radius_um,
        g_leak_S_per_m2=scenario.g_leak_S_per_m2,
        e_leak_mV=scenario.e_leak_mV,
        Cm_F_per_m2=scenario.C_M_F_per_m2,
        V_m_xt_V=fem.V_m_xt_V, sample_x_um=fem.x_um,
        t_s=fem.t_s, n_seg=50,
    )
    V_e_lsa_fem_uV = line_source_potential(
        probes_arr, fem_imem.p1_um, fem_imem.p2_um, fem_imem.imem_st,
        sigma_S_per_m=cgx_sigma_e_S_per_m(), r_min_um=1.0,
    )[:, -1] * 1e6

    print()
    print(f"{'r [µm]':>8s}  {'FEM direct':>12s}  {'LSA(NEU_im)':>12s}  {'LSA(FEM_im)':>12s}  {'ratio FEM/LSA(NEU)':>22s}")
    for i, r in enumerate(radii_um):
        ratio = V_e_fem_direct_uV[i] / V_e_lsa_neuron_uV[i] if V_e_lsa_neuron_uV[i] != 0 else float("nan")
        print(f"{r:8.1f}  {V_e_fem_direct_uV[i]:12.3f}  {V_e_lsa_neuron_uV[i]:12.3f}  "
              f"{V_e_lsa_fem_uV[i]:12.3f}  {ratio:22.2f}")

    # Plot — log-log to see the decay shapes
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    ax = axes[0]
    ax.loglog(radii_um, np.abs(V_e_fem_direct_uV), "o-", color="C0", linewidth=1.6,
              label="FEM (direct 3D V_e)")
    ax.loglog(radii_um, np.abs(V_e_lsa_neuron_uV), "s--", color="C1", linewidth=1.4,
              label="LSA on NEURON i_mem")
    ax.loglog(radii_um, np.abs(V_e_lsa_fem_uV), "^:", color="C2", linewidth=1.4,
              label="LSA on FEM i_mem")
    ax.axvline(scenario.radius_um, color="k", linestyle=":", linewidth=0.7, alpha=0.5,
               label=f"membrane (r={scenario.radius_um})")
    ax.axvline(scenario.radius_um + scenario.ecs_pad_um, color="grey", linestyle=":",
               linewidth=0.7, alpha=0.5,
               label=f"box wall (r={scenario.radius_um + scenario.ecs_pad_um:.0f})")
    ax.set_xlabel("radial distance r [µm]")
    ax.set_ylabel("V_e [µV]")
    ax.set_title("V_e(r) at z=-300 µm, log-log")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3, which="both")

    ax = axes[1]
    ratio = V_e_fem_direct_uV / V_e_lsa_neuron_uV
    ax.semilogx(radii_um, ratio, "o-", color="C0", linewidth=1.6)
    ax.axhline(1.0, color="k", linestyle=":", linewidth=0.7, alpha=0.5,
               label="parity (FEM = LSA)")
    ax.axvline(scenario.radius_um, color="k", linestyle=":", linewidth=0.7, alpha=0.5)
    ax.set_xlabel("radial distance r [µm]")
    ax.set_ylabel("FEM / LSA(NEURON i_mem)")
    ax.set_title("Near-field FEM/LSA discrepancy ratio")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3, which="both")

    fig.suptitle("V_e radial decay: FEM-direct vs line-source approximation", fontsize=11)
    fig.tight_layout()
    out = fig_dir / "m1_v_e_radial_decay.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"\nfigure saved to {out}")


if __name__ == "__main__":
    main()
