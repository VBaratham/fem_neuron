"""Best-case M3.5 FEM-vs-NEURON comparison on the M1 IClamp scenario.

Conditions:
  - L=1000 µm, d=10 µm passive cable
  - graded `cylinder_graded` mesher (NOT branched mesher)
  - pad=1000 µm, h_membrane=1.5 µm, h_outer=80 µm
  - patched-Dirichlet BC (dirichlet_concentrations_at_wall=False)
  - I_inj=0.5 nA at sec(0)

Produces a single 4-panel figure summarizing the closest agreement we
have on this geometry:
  - V_m(t) at sec(0)
  - V_m(z) at t_final
  - V_e(r) at z=-300 µm (t_final), FEM vs LSA(NEURON i_mem) vs LSA(FEM i_mem)
  - V_e(t) at one near-cable probe
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from fem_neuron._validation import (
    CylinderScenario, run_fem, run_neuron,
    cgx_sigma_e_S_per_m, line_source_potential,
    fem_passive_imem_from_vm,
)


def main():
    fig_dir = Path(__file__).parent / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    probes = tuple(
        (0.0, float(r), -300.0) for r in np.geomspace(6.0, 900.0, 12)
    )

    scen = CylinderScenario(
        L_um=1000.0, diam_um=10.0,
        Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
        e_leak_mV=-70.0, v_init_mV=-70.0,
        t_stop_ms=50.0, dt_ms=0.5,
        sample_x_norm=(0.0, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0),
        I_inj_nA=0.5, inj_x_norm=0.0, inj_extent_norm=0.10,
        ecs_pad_um=1000.0,
        use_graded_mesh=True,
        graded_h_membrane_um=1.5,
        graded_h_outer_um=80.0,
        graded_grade_distance_um=300.0,
        outer_wall_bc="dirichlet",
        dirichlet_concentrations_at_wall=False,
        direct_solver=False,
        probe_positions_um=probes,
    )

    print("Running NEURON ...")
    neu = run_neuron(scen, record_imem=True)
    print("Running FEM (cylinder_graded mesher, pad=1000, h_m=1.5) ...")
    with tempfile.TemporaryDirectory(prefix="m1_best_") as tmp:
        fem = run_fem(scen, work_dir=Path(tmp))

    # ---- numerical summary ----
    final = -1
    print("\nV_m at t_final, FEM vs NEURON:")
    for x_norm, fv, nv in zip(
        scen.sample_x_norm,
        fem.V_m_xt_V[:, final] * 1e3,
        neu.V_m_xt_V[:, final] * 1e3,
    ):
        print(f"  sec({x_norm:.2f}): FEM {fv:7.3f}  NEURON {nv:7.3f}  Δ {nv-fv:+6.3f} mV")

    # ---- LSA on NEURON i_mem at the same probes ----
    probes_arr = np.asarray(probes)
    sigma = cgx_sigma_e_S_per_m()
    V_e_lsa_neu = line_source_potential(
        probes_arr, neu.extra["imem_recording"].p1_um, neu.extra["imem_recording"].p2_um,
        neu.extra["imem_recording"].imem_st, sigma_S_per_m=sigma, r_min_um=1.0,
    ) * 1e6   # → µV

    # LSA on FEM i_mem (computed from V_m via passive cable model).
    sample_x_um = np.asarray(scen.sample_x_norm) * scen.L_um
    fem_imem = fem_passive_imem_from_vm(
        L_um=scen.L_um,
        radius_um=scen.diam_um / 2.0,
        g_leak_S_per_m2=scen.g_leak_S_per_m2,
        e_leak_mV=scen.e_leak_mV,
        Cm_F_per_m2=scen.Cm_uF_cm2 * 1e-2,
        V_m_xt_V=fem.V_m_xt_V,
        sample_x_um=sample_x_um,
        t_s=fem.t_s,
    )
    V_e_lsa_fem = line_source_potential(
        probes_arr, fem_imem.p1_um, fem_imem.p2_um, fem_imem.imem_st,
        sigma_S_per_m=sigma, r_min_um=1.0,
    ) * 1e6
    fem_t_ms = fem.t_s * 1e3
    V_e_lsa_neu_at_fem_t = np.zeros_like(V_e_lsa_neu[:, :len(fem_t_ms)])
    for p in range(probes_arr.shape[0]):
        V_e_lsa_neu_at_fem_t[p] = np.interp(
            fem_t_ms, neu.extra["imem_recording"].t_ms, V_e_lsa_neu[p],
        )

    fem_v_e = fem.extra["V_e_probe_xt_V"] * 1e6  # µV

    # ---- 4-panel figure ----
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    ax = axes[0, 0]
    ax.plot(neu.t_s * 1e3, neu.V_m_xt_V[0] * 1e3, "--", color="C1",
            linewidth=1.5, label="NEURON")
    ax.plot(fem.t_s * 1e3, fem.V_m_xt_V[0] * 1e3, "-", color="C0",
            linewidth=1.5, label="FEM")
    ax.set_xlabel("t [ms]")
    ax.set_ylabel("V_m at sec(0) [mV]")
    ax.set_title("V_m(t) at injection site")
    ax.legend(); ax.grid(alpha=0.3)

    ax = axes[0, 1]
    x_um = np.asarray(scen.sample_x_norm) * scen.L_um
    ax.plot(x_um, neu.V_m_xt_V[:, final] * 1e3, "s--", color="C1",
            linewidth=1.5, label="NEURON")
    ax.plot(x_um, fem.V_m_xt_V[:, final] * 1e3, "o-", color="C0",
            linewidth=1.5, label="FEM")
    ax.set_xlabel("x along cable [µm]")
    ax.set_ylabel("V_m at t_final [mV]")
    ax.set_title(f"V_m(x) at t={fem.t_s[final]*1e3:.1f} ms")
    ax.legend(); ax.grid(alpha=0.3)

    ax = axes[1, 0]
    radii = probes_arr[:, 1]
    ax.loglog(radii, np.abs(fem_v_e[:, final]), "o-", color="C0",
              linewidth=1.5, label="FEM (direct 3D V_e)")
    ax.loglog(radii, np.abs(V_e_lsa_neu_at_fem_t[:, final]), "s--", color="C1",
              linewidth=1.4, label="LSA on NEURON i_mem")
    ax.loglog(radii, np.abs(V_e_lsa_fem[:, final]), "^:", color="C2",
              linewidth=1.4, label="LSA on FEM i_mem")
    ax.set_xlabel("radial distance r [µm]")
    ax.set_ylabel("|V_e| at t_final [µV]")
    ax.set_title(f"V_e(r) at z=-300 µm, t={fem.t_s[final]*1e3:.1f} ms")
    ax.legend(); ax.grid(alpha=0.3, which="both")

    ax = axes[1, 1]
    p_idx = 0  # nearest probe (r=6 µm)
    ax.plot(fem_t_ms, fem_v_e[p_idx], "-", color="C0",
            linewidth=1.5, label="FEM (direct)")
    ax.plot(fem_t_ms, V_e_lsa_neu_at_fem_t[p_idx], "--", color="C1",
            linewidth=1.4, label="LSA on NEURON i_mem")
    ax.plot(fem_t_ms, V_e_lsa_fem[p_idx], ":", color="C2",
            linewidth=1.4, label="LSA on FEM i_mem")
    ax.set_xlabel("t [ms]")
    ax.set_ylabel(f"V_e [µV] at probe r={radii[p_idx]:.0f} µm")
    ax.set_title(f"V_e(t) at the nearest probe")
    ax.legend(); ax.grid(alpha=0.3)

    fig.suptitle(
        "M3.5 best-case FEM vs NEURON  |  L=1000 µm, d=10 µm, pad=1000 µm, "
        "h_membrane=1.5 µm  |  cylinder_graded mesher",
        fontsize=11,
    )
    fig.tight_layout()
    out = fig_dir / "m1_best_comparison.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"saved {out}")

    # Numerical summary at t_final
    print("\nV_e at t_final [µV]:")
    print(f"  {'r [µm]':>8}  {'FEM':>8}  {'LSA(NEU)':>10}  {'LSA(FEM)':>10}  "
          f"{'FEM/LSA(NEU)':>14}")
    for r, fv, ln, lf in zip(
        radii, fem_v_e[:, final],
        V_e_lsa_neu_at_fem_t[:, final], V_e_lsa_fem[:, final],
    ):
        ratio = fv / ln if ln != 0 else float("nan")
        print(f"  {r:8.1f}  {fv:8.3f}  {ln:10.3f}  {lf:10.3f}  {ratio:14.2f}")


if __name__ == "__main__":
    main()
