"""M6 V_e comparison: codegen-emitted HH vs cgx hand-written HH vs NEURON-LSA.

Same M3 single-compartment setup as `m6_hh_generated_compare.py`, but
extended with the M3.5-grade graded ECS mesh (pad=1000 µm, h_membrane=1.5 µm)
so V_e at probes is meaningful (no finite-box artifact).

Three configurations, V_e measured at three probes (r=15, 50, 150 µm at z=0):

    1. NEURON HH with i_membrane recording → LSA-derived V_e (1D-cable
       infinite-medium reference, the standard ephys post-processing).
    2. FEM with cgx hand-written `HodgkinHuxley` → V_e_probe (FEM-direct,
       3D Laplace solve in a finite ECS).
    3. FEM with `HhGenerated` (M6 codegen) → V_e_probe.

Compares all three V_e traces over time at each probe. Acceptance:
HhGenerated's V_e shape should track cgx's (similar peak/AHP morphology
in V_e), with offsets explained by the leak-structure differences
documented in the V_m comparison driver.

Note: NEURON and FEM produce *slightly different* V_m timing / peaks
(see `m6_hh_generated_compare.py`). V_e differences therefore reflect
both AP timing differences and any differences in the membrane current
profile at any given V_m.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np


def main():
    fig_dir = Path(__file__).parent / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    from fem_neuron._validation import (
        CylinderScenario, cgx_sigma_e_S_per_m, line_source_potential,
        run_fem, run_neuron,
    )

    # M3.5-grade mesh: graded with pad=1000 µm so V_e at probes ≤ 150 µm
    # is far from the finite-box wall.
    base = dict(
        L_um=20.0, diam_um=20.0,
        Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
        e_leak_mV=-65.0, v_init_mV=-65.0,
        t_stop_ms=20.0, dt_ms=0.025,
        sample_x_norm=(0.0, 0.5, 1.0),
        I_inj_nA=0.5, inj_x_norm=0.5, inj_extent_norm=1.0,
        direct_solver=False,
        ecs_pad_um=1000.0,
        use_graded_mesh=True,
        graded_h_membrane_um=1.5,
        graded_h_outer_um=80.0,
        graded_grade_distance_um=300.0,
        probe_positions_um=(
            (15.0, 0.0, 0.0),
            (50.0, 0.0, 0.0),
            (150.0, 0.0, 0.0),
        ),
    )

    print("Running NEURON HH with i_mem recording (LSA reference) ...")
    t0 = time.time()
    neu = run_neuron(CylinderScenario(**base, mechanism="hh"), record_imem=True)
    neu_imem = neu.extra["imem_recording"]
    print(f"  done in {time.time()-t0:.1f}s")

    print("Running FEM with cgx hand-written HH (graded mesh) ...")
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="fem_m6ve_cgx_") as tmp:
        fem_cgx = run_fem(CylinderScenario(**base, mechanism="hh"), work_dir=Path(tmp))
    print(f"  done in {time.time()-t0:.1f}s")

    print("Running FEM with HhGenerated (graded mesh) ...")
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="fem_m6ve_gen_") as tmp:
        fem_gen = run_fem(CylinderScenario(**base, mechanism="hh_generated"), work_dir=Path(tmp))
    print(f"  done in {time.time()-t0:.1f}s")

    probes = np.asarray(base["probe_positions_um"])
    n_probes = probes.shape[0]
    t_fem_ms = fem_cgx.t_s * 1e3

    V_e_cgx_PT = fem_cgx.extra["V_e_probe_xt_V"]                # (n_probes, n_t_fem)
    V_e_gen_PT = fem_gen.extra["V_e_probe_xt_V"]                # same shape

    # NEURON i_mem → LSA at probes; resampled onto FEM time grid for plotting.
    V_e_lsa_neu_PT = line_source_potential(
        probes, neu_imem.p1_um, neu_imem.p2_um, neu_imem.imem_st,
        sigma_S_per_m=cgx_sigma_e_S_per_m(), r_min_um=1.0,
    )                                                            # (n_probes, n_t_neu)
    V_e_lsa_resamp_PT = np.zeros((n_probes, len(t_fem_ms)))
    for p in range(n_probes):
        V_e_lsa_resamp_PT[p] = np.interp(t_fem_ms, neu_imem.t_ms, V_e_lsa_neu_PT[p])

    print()
    print(f"{'probe r [µm]':<14s}  {'cgx peak [µV]':>16s}  {'gen peak [µV]':>16s}  "
          f"{'NEU-LSA peak [µV]':>20s}  {'cgx-vs-gen peak Δ [µV]':>24s}")
    print("-" * 100)
    for i, p in enumerate(probes):
        r = float((p[0] ** 2 + p[1] ** 2) ** 0.5)
        cgx_peak = np.abs(V_e_cgx_PT[i]).max() * 1e6
        gen_peak = np.abs(V_e_gen_PT[i]).max() * 1e6
        lsa_peak = np.abs(V_e_lsa_resamp_PT[i]).max() * 1e6
        diff_peak = np.abs(V_e_cgx_PT[i] - V_e_gen_PT[i]).max() * 1e6
        print(f"{r:14.0f}  {cgx_peak:16.2f}  {gen_peak:16.2f}  {lsa_peak:20.2f}  {diff_peak:24.2f}")

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(n_probes, 1, figsize=(10, 3 * n_probes), sharex=True)
    if n_probes == 1:
        axes = [axes]
    for i, ax in enumerate(axes):
        r = float((probes[i, 0] ** 2 + probes[i, 1] ** 2) ** 0.5)
        ax.plot(t_fem_ms, V_e_lsa_resamp_PT[i] * 1e6, "-", color="k", linewidth=1.4,
                label="NEURON i_mem → LSA")
        ax.plot(t_fem_ms, V_e_cgx_PT[i] * 1e6, "--", color="C0", linewidth=1.4,
                label="FEM cgx HH (direct)")
        ax.plot(t_fem_ms, V_e_gen_PT[i] * 1e6, ":", color="C3", linewidth=1.7,
                label="FEM HhGenerated (direct, M6 codegen)")
        ax.set_ylabel("V_e [µV]")
        ax.set_title(f"probe r={r:.0f} µm at z=0 µm", fontsize=10)
        ax.legend(loc="best", fontsize=9)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("t [ms]")
    fig.suptitle("M6 — V_e at ECS probes: codegen HH vs cgx HH vs NEURON-LSA", fontsize=11)
    fig.tight_layout()
    out = fig_dir / "m6_hh_generated_v_e_compare.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"\nfigure saved to {out}")


if __name__ == "__main__":
    main()
