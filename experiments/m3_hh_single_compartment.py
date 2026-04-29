"""M3: HH single compartment — trigger an action potential and compare AP shape vs NEURON.

Drives the FEM simulation through the `from fem_neuron import h` shim — the
same NEURON-style API a user would write. Then runs the equivalent script
through real NEURON for comparison.

Setup:
- A short fat cylinder (L=20 µm, d=20 µm) approximating a single isopotential
  compartment (no spatial cable structure). λ ≫ L, so V_m is uniform.
- HH mechanism (Na, K, leak).
- Continuous depolarizing current (~0.5 nA) to trigger repetitive firing.
- Compare V_m(t) at the center of the compartment.

Also runs a parallel FEM scenario via the direct CylinderScenario API to
extract V_e at probe positions in the ECS, plus a NEURON run with
i_membrane recording, and compares FEM-direct V_e against LSA-on-NEURON-
i_membrane V_e at the same probes. (FEM-derived i_membrane is not yet
extracted for HH — that needs HH-specific code.)

Note: cgx's HH uses Nernst potentials computed from concentrations
(E_Na ≈ +64 mV, E_K ≈ -90 mV at default concentrations). We override
NEURON's hh ena/ek to match for an apples-to-apples AP shape comparison.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np


def run_via_shim() -> tuple[np.ndarray, np.ndarray]:
    """Run the FEM HH single-compartment via fem_neuron's h shim."""
    from fem_neuron import h

    # Reset shim state (singleton: clear any prior section/clamp/vec collected)
    h._sections = []
    h._iclamps = []
    h._vectors = []
    h._v_init = None

    sec = h.Section(name="cyl")
    sec.L = 20.0
    sec.diam = 20.0
    sec.Ra = 100.0
    sec.cm = 1.0
    sec.nseg = 1
    sec.insert("hh")
    # Match cgx's Nernst E values for direct AP shape comparison
    for seg in sec:
        seg.ena = 64.0
        seg.ek = -90.0

    clamp = h.IClamp(sec(0.5))
    clamp.delay = 0.0
    clamp.dur = 20.0
    clamp.amp = 0.5

    v_vec = h.Vector().record(sec(0.5)._ref_v)
    t_vec = h.Vector().record(h._ref_t)

    h.dt = 0.025
    h.finitialize(-65.0)
    h.continuerun(20.0)

    return np.array(t_vec.to_python()), np.array(v_vec.to_python())


def run_via_neuron() -> tuple[np.ndarray, np.ndarray]:
    """Run the same simulation in real NEURON."""
    from neuron import h

    h.load_file("stdrun.hoc")
    sec = h.Section(name="cyl")
    sec.L = 20.0
    sec.diam = 20.0
    sec.Ra = 100.0
    sec.cm = 1.0
    sec.nseg = 1
    sec.insert("hh")
    for seg in sec:
        seg.ena = 64.0
        seg.ek = -90.0

    clamp = h.IClamp(sec(0.5))
    clamp.delay = 0.0
    clamp.dur = 20.0
    clamp.amp = 0.5

    v_vec = h.Vector().record(sec(0.5)._ref_v)
    t_vec = h.Vector().record(h._ref_t)

    h.dt = 0.025
    h.finitialize(-65.0)
    h.continuerun(20.0)
    return np.array(t_vec.to_python()), np.array(v_vec.to_python())


def run_v_e_comparison(fig_dir: Path):
    """Run a parallel FEM scenario (direct API) + NEURON-with-imem-recording
    and compare V_e at probes between FEM-direct and LSA(NEURON i_mem).
    """
    from fem_neuron._validation import (
        CylinderScenario,
        cgx_sigma_e_S_per_m,
        line_source_potential,
        run_fem,
        run_neuron,
    )

    scenario = CylinderScenario(
        L_um=20.0, diam_um=20.0,
        Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
        e_leak_mV=-65.0, v_init_mV=-65.0,
        t_stop_ms=20.0, dt_ms=0.025,
        sample_x_norm=(0.0, 0.5, 1.0),
        I_inj_nA=0.5, inj_x_norm=0.5, inj_extent_norm=1.0,
        mechanism="hh",
        direct_solver=False,
        # M3.5: graded mesh + mm-scale pad so the box is far enough away
        # that finite-box artifacts don't pollute the V_e probes.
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

    with tempfile.TemporaryDirectory(prefix="fem_m3_") as tmp:
        print("  running FEM HH (direct API) for V_e probes ...")
        fem_res = run_fem(scenario, work_dir=Path(tmp))
    print("  running NEURON HH with i_membrane recording ...")
    neu_res = run_neuron(scenario, record_imem=True)

    probes = np.asarray(scenario.probe_positions_um)
    n_probes = probes.shape[0]
    t_ms = fem_res.t_s * 1e3

    V_e_fem_direct_PT = fem_res.extra["V_e_probe_xt_V"]
    probes_actual = fem_res.extra["probe_positions_um_actual"]

    neu_imem = neu_res.extra["imem_recording"]
    V_e_lsa_neuron_PT = line_source_potential(
        probes, neu_imem.p1_um, neu_imem.p2_um, neu_imem.imem_st,
        sigma_S_per_m=cgx_sigma_e_S_per_m(), r_min_um=1.0,
    )
    V_e_lsa_resamp = np.zeros((n_probes, len(t_ms)))
    for p in range(n_probes):
        V_e_lsa_resamp[p] = np.interp(t_ms, neu_imem.t_ms, V_e_lsa_neuron_PT[p])

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(n_probes, 1, figsize=(8, 2.5 * n_probes), sharex=True)
    if n_probes == 1:
        axes = [axes]
    for p in range(n_probes):
        ax = axes[p]
        x_um, y_um, z_um = probes[p]
        x_act, y_act, z_act = probes_actual[p]
        ax.plot(t_ms, V_e_fem_direct_PT[p] * 1e6, "-", color="C0", linewidth=1.6,
                label="FEM (direct 3D V_e)")
        ax.plot(t_ms, V_e_lsa_resamp[p] * 1e6, "--", color="C1", linewidth=1.4,
                label="LSA on NEURON i_mem")
        ax.set_ylabel("V_e [µV]")
        ax.set_title(
            f"probe ({x_um:.0f}, {y_um:.0f}, {z_um:.0f}) µm "
            f"[snapped to ({x_act:.1f}, {y_act:.1f}, {z_act:.1f})]"
        )
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("t [ms]")
    fig.suptitle("M3 — V_e at probes during HH spikes: FEM vs LSA", fontsize=11)
    fig.tight_layout()
    out = fig_dir / "m3_hh_v_e_lsa.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"V_e comparison saved to {out}")


def main():
    fig_dir = Path(__file__).parent / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("Running NEURON HH ...")
    t_neu, v_neu = run_via_neuron()
    print(f"  V_m_NEURON range: {v_neu.min():.2f} to {v_neu.max():.2f} mV")

    print("Running FEM HH (via fem_neuron.h shim) ...")
    t_fem, v_fem = run_via_shim()
    print(f"  V_m_FEM range: {v_fem.min():.2f} to {v_fem.max():.2f} mV")

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(t_neu, v_neu, "--", color="C1", label="NEURON HH", linewidth=1.5)
    ax.plot(t_fem, v_fem, "-", color="C0", label="FEM HH (via fem_neuron.h)", linewidth=1.5)
    ax.set_xlabel("t [ms]")
    ax.set_ylabel("V_m [mV]")
    ax.set_title("M3 — HH single compartment AP, I_inj=0.5 nA (driven via h shim)")
    ax.legend(loc="best", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = fig_dir / "m3_hh_single_compartment.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"figure saved to {out}")

    print("\nRunning V_e LSA comparison ...")
    run_v_e_comparison(fig_dir)


if __name__ == "__main__":
    main()
