"""Sweep ECS pad to test whether V_e at probes converges toward the
line-source approximation as the ECS box grows.

LSA assumes V_e = 0 at infinity (free-space Green's function). FEM
imposes V_e = 0 at finite box walls (Dirichlet BC). For probes far
from the wall, the two should agree. For probes close to the wall,
finite-box effects inflate V_e significantly.

This sweep runs the same M1 IClamp scenario at increasing pad sizes
and records V_e at fixed probes. We expect the FEM V_e at the probes
to decay toward the LSA prediction as pad → ∞.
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

    base_kwargs = dict(
        L_um=1000.0, diam_um=10.0,
        Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
        e_leak_mV=-70.0, v_init_mV=-70.0,
        t_stop_ms=30.0, dt_ms=0.5,
        sample_x_norm=(0.0, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0),
        I_inj_nA=0.5, inj_x_norm=0.0, inj_extent_norm=0.10,
        direct_solver=False,
        # Probes at the same physical positions in every run (z=-300, near
        # injection but not at it; r=10, 25, 40 µm).
        probe_positions_um=(
            (10.0, 0.0, -300.0),
            (25.0, 0.0, -300.0),
            (40.0, 0.0, -300.0),
        ),
    )

    # Sweep pad. Keep n_lateral scaled so lateral cell size stays ~10 µm.
    # Box half-width = R + pad. cells of 10 µm → n_lateral = 2*(R+pad)/10.
    # pad=50 → n=11, pad=100 → n=21, pad=200 → n=41
    sweep = [
        (50.0, 11),
        (100.0, 21),
        (200.0, 41),
    ]

    # NEURON once (independent of pad)
    print("Running NEURON ...")
    neu = run_neuron(CylinderScenario(**base_kwargs), record_imem=True)
    neu_imem = neu.extra["imem_recording"]

    probes = np.asarray(base_kwargs["probe_positions_um"])

    # LSA on NEURON i_membrane (independent of pad — represents infinite-medium reference)
    V_e_lsa_neuron = line_source_potential(
        probes, neu_imem.p1_um, neu_imem.p2_um, neu_imem.imem_st,
        sigma_S_per_m=cgx_sigma_e_S_per_m(), r_min_um=1.0,
    )
    # final-time value at each probe
    V_e_lsa_neuron_final_uV = V_e_lsa_neuron[:, -1] * 1e6

    print()
    print(f"LSA on NEURON i_mem at probes (final t):")
    for i, p in enumerate(probes):
        print(f"  ({p[0]:4.0f}, {p[1]:4.0f}, {p[2]:5.0f}) µm → {V_e_lsa_neuron_final_uV[i]:7.2f} µV")

    rows = []
    for pad, n_lateral in sweep:
        print(f"\n=== pad={pad} µm, n_lateral={n_lateral} ===")
        with tempfile.TemporaryDirectory(prefix=f"fem_pad{int(pad)}_") as tmp:
            scenario = CylinderScenario(
                **base_kwargs,
                ecs_pad_um=pad,
                n_lateral=n_lateral,
            )
            fem = run_fem(scenario, work_dir=Path(tmp))
        V_e_fem = fem.extra["V_e_probe_xt_V"][:, -1] * 1e6  # final t, µV
        # LSA on FEM-derived i_membrane
        fem_imem = fem_passive_imem_from_vm(
            L_um=scenario.L_um, radius_um=scenario.radius_um,
            g_leak_S_per_m2=scenario.g_leak_S_per_m2,
            e_leak_mV=scenario.e_leak_mV,
            Cm_F_per_m2=scenario.C_M_F_per_m2,
            V_m_xt_V=fem.V_m_xt_V, sample_x_um=fem.x_um,
            t_s=fem.t_s, n_seg=50,
        )
        V_e_lsa_fem = line_source_potential(
            probes, fem_imem.p1_um, fem_imem.p2_um, fem_imem.imem_st,
            sigma_S_per_m=cgx_sigma_e_S_per_m(), r_min_um=1.0,
        )[:, -1] * 1e6
        v_m_inj = fem.V_m_xt_V[0, -1] * 1e3
        rows.append((pad, n_lateral, v_m_inj, V_e_fem.copy(),
                     V_e_lsa_fem.copy()))
        print(f"  V_m_inj_FEM = {v_m_inj:.2f} mV")
        print(f"  Probe V_e (µV):")
        print(f"    {'r,z':>10s}  {'FEM direct':>12s}  {'LSA(FEM_im)':>12s}  {'LSA(NEU_im)':>12s}")
        for i, p in enumerate(probes):
            r = (p[0]**2 + p[1]**2)**0.5
            print(f"    r={r:3.0f}, z={p[2]:4.0f}  "
                  f"{V_e_fem[i]:12.2f}  {V_e_lsa_fem[i]:12.2f}  {V_e_lsa_neuron_final_uV[i]:12.2f}")

    # Plot
    import matplotlib.pyplot as plt
    pads_arr = np.array([r[0] for r in rows])
    fem_direct_arr = np.array([r[3] for r in rows])     # (n_pads, n_probes)
    lsa_fem_arr = np.array([r[4] for r in rows])

    fig, axes = plt.subplots(probes.shape[0], 1, figsize=(8, 2.5 * probes.shape[0]),
                              sharex=True)
    if probes.shape[0] == 1:
        axes = [axes]
    for i, (ax, p) in enumerate(zip(axes, probes)):
        r = (p[0]**2 + p[1]**2)**0.5
        ax.plot(pads_arr, fem_direct_arr[:, i], "o-", color="C0", linewidth=1.6,
                label="FEM (direct 3D V_e)")
        ax.plot(pads_arr, lsa_fem_arr[:, i], "s--", color="C2", linewidth=1.4,
                label="LSA on FEM i_mem")
        ax.axhline(V_e_lsa_neuron_final_uV[i], color="C1", linestyle=":", linewidth=1.4,
                   label=f"LSA on NEURON i_mem = {V_e_lsa_neuron_final_uV[i]:.2f} µV")
        ax.set_ylabel("V_e [µV]")
        ax.set_title(f"probe r={r:.0f} µm at z={p[2]:.0f} µm")
        ax.legend(loc="best", fontsize=9)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("ECS pad [µm]")
    fig.suptitle("V_e at probes vs ECS pad — does FEM converge to LSA?", fontsize=11)
    fig.tight_layout()
    out = fig_dir / "m1_v_e_pad_trend.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"\nfigure saved to {out}")


if __name__ == "__main__":
    main()
