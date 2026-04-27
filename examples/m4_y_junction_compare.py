"""M4 acceptance: branched Y-junction passive cable, FEM vs NEURON for V_m
and FEM-direct V_e vs LSA-on-NEURON-i_mem for V_e.

Geometry:
  - Parent: 200 µm along +z, diameter 4 µm.
  - Two children: each 200 µm, at right angles to each other in the xy
    plane at the end of the parent (z=200). Children go +x and -x.
  - All same diameter (M4 stage 3a constraint).
  - Cable lengths chosen to match the parameters that the M4 stage 3
    branched-mesh acceptance test uses (gmsh's boolean fragment was
    flaky for our larger cables on this machine).

Stim:
  - IClamp 0.5 nA at parent(0.0) (proximal end).

Mesh (FEM):
  - Graded gmsh; parameters mirror tests/test_branched.py.

Probes (V_m at sample positions on the cable):
  - parent(0.0) — injection site
  - parent(1.0) — branch point
  - daughter1(0.5), daughter2(0.5) — midpoints of each daughter
  - daughter1(1.0), daughter2(1.0) — tips

Probes (V_e in ECS for LSA comparison):
  - eight 3D points at increasing perpendicular distance from the parent
    cable midpoint
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np


def build_neuron_y_junction():
    """Build the same Y-junction in real NEURON. Returns (sections, soma_seg)
    where sections is a dict {parent, ch1, ch2} and soma_seg is parent(0)."""
    from neuron import h
    h.load_file("stdrun.hoc")

    p = h.Section(name="parent")
    p.L = 200; p.diam = 4
    p.Ra = 100; p.cm = 1
    p.nseg = 21

    ch1 = h.Section(name="ch1")
    ch1.L = 200; ch1.diam = 4
    ch1.Ra = 100; ch1.cm = 1
    ch1.nseg = 21

    ch2 = h.Section(name="ch2")
    ch2.L = 200; ch2.diam = 4
    ch2.Ra = 100; ch2.cm = 1
    ch2.nseg = 21

    ch1.connect(p, 1.0, 0.0)
    ch2.connect(p, 1.0, 0.0)

    for s in (p, ch1, ch2):
        s.insert("pas")
        for seg in s:
            seg.pas.g = 1e-4
            seg.pas.e = -70.0

    # 3D coordinates for LSA: parent along +z; daughters at right angles
    h.pt3dclear(sec=p)
    h.pt3dadd(0.0, 0.0, 0.0, 4.0, sec=p)
    h.pt3dadd(0.0, 0.0, 200.0, 4.0, sec=p)
    h.pt3dclear(sec=ch1)
    h.pt3dadd(0.0, 0.0, 200.0, 4.0, sec=ch1)
    h.pt3dadd(200.0, 0.0, 200.0, 4.0, sec=ch1)
    h.pt3dclear(sec=ch2)
    h.pt3dadd(0.0, 0.0, 200.0, 4.0, sec=ch2)
    h.pt3dadd(-200.0, 0.0, 200.0, 4.0, sec=ch2)

    return {"parent": p, "ch1": ch1, "ch2": ch2}


def run_neuron(t_stop_ms=50.0, dt_ms=0.5, I_inj_nA=0.5):
    from neuron import h
    secs = build_neuron_y_junction()
    p, ch1, ch2 = secs["parent"], secs["ch1"], secs["ch2"]

    iclamp = h.IClamp(p(0.0))
    iclamp.delay = 0.0; iclamp.dur = t_stop_ms; iclamp.amp = I_inj_nA

    # V_m sample vectors at six positions
    v_inj = h.Vector().record(p(0.0)._ref_v)
    v_branch = h.Vector().record(p(1.0)._ref_v)
    v_mid1 = h.Vector().record(ch1(0.5)._ref_v)
    v_mid2 = h.Vector().record(ch2(0.5)._ref_v)
    v_tip1 = h.Vector().record(ch1(1.0)._ref_v)
    v_tip2 = h.Vector().record(ch2(1.0)._ref_v)
    t_vec = h.Vector().record(h._ref_t)

    # i_membrane recording for LSA
    from fem_neuron._validation.line_source import (
        record_neuron_segment_imem, finalize_neuron_recording,
    )
    imem_rec, imem_handles = record_neuron_segment_imem([p, ch1, ch2])

    h.dt = dt_ms
    h.finitialize(-70.0)
    h.continuerun(t_stop_ms)

    imem = finalize_neuron_recording(imem_rec, imem_handles, t_vec)

    return {
        "t_ms": np.asarray(t_vec.to_python()),
        "v_inj":   np.asarray(v_inj.to_python()),
        "v_branch":np.asarray(v_branch.to_python()),
        "v_mid1":  np.asarray(v_mid1.to_python()),
        "v_mid2":  np.asarray(v_mid2.to_python()),
        "v_tip1":  np.asarray(v_tip1.to_python()),
        "v_tip2":  np.asarray(v_tip2.to_python()),
        "imem": imem,
    }


def run_fem(t_stop_ms=50.0, dt_ms=0.5, I_inj_nA=0.5, probes_um=()):
    from fem_neuron.mesh.branched import SectionPath
    from fem_neuron._validation.branched_compare import (
        BranchedScenario, run_fem_branched,
    )

    parent = SectionPath(
        points_um=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 200.0]]), diameter_um=4.0,
    )
    ch1 = SectionPath(
        points_um=np.array([[0.0, 0.0, 200.0], [200.0, 0.0, 200.0]]), diameter_um=4.0,
    )
    ch2 = SectionPath(
        points_um=np.array([[0.0, 0.0, 200.0], [-200.0, 0.0, 200.0]]), diameter_um=4.0,
    )

    # V_m sample positions (matching the NEURON sample points). Each is on
    # the cable lateral surface (offset by r=2 in y) so the membrane DOF
    # locator finds them.
    v_m_samples = (
        (0.0, 2.0, 0.0),       # parent(0) injection
        (0.0, 2.0, 200.0),     # parent(1) branch point
        (100.0, 2.0, 200.0),   # ch1(0.5)
        (-100.0, 2.0, 200.0),  # ch2(0.5)
        (200.0, 2.0, 200.0),   # ch1(1.0)
        (-200.0, 2.0, 200.0),  # ch2(1.0)
    )

    scen = BranchedScenario(
        sections=[parent, ch1, ch2],
        Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
        e_leak_mV=-70.0, v_init_mV=-70.0,
        t_stop_ms=t_stop_ms, dt_ms=dt_ms,
        mechanism="passive",
        I_inj_nA=I_inj_nA,
        inj_position_um=(0.0, 0.0, 0.0),
        inj_radius_um=10.0,
        # 2× M3.5-grade pad: pad=2000 µm to test whether even larger
        # ECS box closes the residual Y-junction V_m gap.
        ecs_pad_um=2000.0,
        graded_h_membrane_um=1.5,
        graded_h_outer_um=100.0,
        graded_grade_distance_um=300.0,
        sample_positions_um=v_m_samples,
        probe_positions_um=tuple(probes_um),
        # Use the patched-Dirichlet path (no concentration pin at the
        # wall) — same as M3.5 to avoid the cgx Dirichlet ECS-conc bug.
        outer_wall_bc="dirichlet",
        dirichlet_concentrations_at_wall=False,
    )
    # MPI-safe shared work_dir: rank 0 creates the tempdir and
    # broadcasts the path so all ranks write to the same shared
    # location (collective XDMF/HDF5 needs this).
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        tmp = tempfile.mkdtemp(prefix="fem_y_")
    else:
        tmp = None
    tmp = comm.bcast(tmp, root=0)
    try:
        res = run_fem_branched(scen, work_dir=Path(tmp))
    finally:
        comm.Barrier()
        if comm.rank == 0:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)

    return {
        "t_ms": res.t_s * 1e3,
        "v_m_xt_V": res.V_m_xt_V,
        "v_e_xt_V": res.extra.get("V_e_probe_xt_V") if probes_um else None,
        "scen": scen,
    }


def main():
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    is_rank0 = comm.rank == 0

    fig_dir = Path(__file__).parent / "figures"
    if is_rank0:
        fig_dir.mkdir(parents=True, exist_ok=True)

    # Probes for V_e LSA comparison: log-spaced perpendicular distances from
    # the parent cable midpoint (at z=100, perpendicular = +y direction).
    # With pad=2000 µm, probes can range out to ~1800 µm before bumping
    # into the box wall.
    probes_um = tuple(
        (0.0, float(r), 100.0) for r in np.geomspace(6.0, 1800.0, 12)
    )

    # NEURON only runs on rank 0 (it's a single-process simulator;
    # running it on every rank wastes work and may corrupt state).
    if is_rank0:
        print("Running NEURON ...")
        neu = run_neuron(t_stop_ms=50.0, dt_ms=0.5, I_inj_nA=0.5)
    else:
        neu = None

    if is_rank0:
        print("Running FEM (graded branched mesh) ...")
    fem = run_fem(t_stop_ms=50.0, dt_ms=0.5, I_inj_nA=0.5, probes_um=probes_um)
    # Plotting + LSA postprocess only on rank 0.
    if not is_rank0:
        return

    # ---- V_m comparison ----
    labels = ["parent(0)", "parent(1)", "ch1(0.5)", "ch2(0.5)", "ch1(1)", "ch2(1)"]
    neu_keys = ["v_inj", "v_branch", "v_mid1", "v_mid2", "v_tip1", "v_tip2"]

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True)
    axes = axes.flatten()
    for i, (label, nkey) in enumerate(zip(labels, neu_keys)):
        ax = axes[i]
        ax.plot(neu["t_ms"], neu[nkey], "--", color="C1",
                linewidth=1.4, label="NEURON")
        ax.plot(fem["t_ms"], fem["v_m_xt_V"][i] * 1e3, "-", color="C0",
                linewidth=1.4, label="FEM")
        ax.set_title(label, fontsize=10)
        ax.set_ylabel("V_m [mV]")
        ax.grid(alpha=0.3)
        if i == 0:
            ax.legend(fontsize=8)
    for ax in axes[3:]:
        ax.set_xlabel("t [ms]")
    fig.suptitle("M4 Y-junction passive — V_m FEM vs NEURON", fontsize=11)
    fig.tight_layout()
    out_vm = fig_dir / "m4_y_junction_v_m.png"
    fig.savefig(out_vm, dpi=130, bbox_inches="tight")
    print(f"saved {out_vm}")

    # ---- V_e LSA comparison ----
    from fem_neuron._validation import cgx_sigma_e_S_per_m, line_source_potential
    probes_arr = np.asarray(probes_um)
    V_e_lsa = line_source_potential(
        probes_arr, neu["imem"].p1_um, neu["imem"].p2_um, neu["imem"].imem_st,
        sigma_S_per_m=cgx_sigma_e_S_per_m(), r_min_um=1.0,
    ) * 1e6
    # Resample LSA traces onto FEM time grid
    V_e_lsa_resamp = np.zeros((probes_arr.shape[0], len(fem["t_ms"])))
    for p in range(probes_arr.shape[0]):
        V_e_lsa_resamp[p] = np.interp(fem["t_ms"], neu["imem"].t_ms, V_e_lsa[p])

    radii = probes_arr[:, 1]                       # y-coord = perpendicular distance
    final_idx = -1
    fem_final = fem["v_e_xt_V"][:, final_idx] * 1e6
    lsa_final = V_e_lsa_resamp[:, final_idx]

    # 3-panel layout: radial decay at t_final, V_e(t) at all probes for FEM,
    # V_e(t) at all probes for LSA. Same y-scale on the two time panels so
    # FEM and LSA dynamics can be compared directly.
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    ax = axes[0]
    ax.loglog(radii, np.abs(fem_final), "o-", color="C0", linewidth=1.6,
              label="FEM (direct 3D V_e)")
    ax.loglog(radii, np.abs(lsa_final), "x:", color="C1", linewidth=1.4,
              label="LSA on NEURON i_mem")
    ax.set_xlabel("perpendicular distance from cable midpoint [µm]")
    ax.set_ylabel("|V_e| at t_final [µV]")
    ax.set_title("V_e radial decay at t={:.1f} ms".format(fem["t_ms"][final_idx]))
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which="both")

    cmap = plt.get_cmap("viridis")
    n_probes = probes_arr.shape[0]
    for p_idx in range(n_probes):
        c = cmap(p_idx / max(1, n_probes - 1))
        axes[1].plot(fem["t_ms"], fem["v_e_xt_V"][p_idx] * 1e6, "-",
                     color=c, linewidth=1.2,
                     label=f"r={radii[p_idx]:.0f} µm")
        axes[2].plot(fem["t_ms"], V_e_lsa_resamp[p_idx], "-",
                     color=c, linewidth=1.2,
                     label=f"r={radii[p_idx]:.0f} µm")

    for ax, title in [(axes[1], "FEM-direct V_e(t)"),
                      (axes[2], "LSA(NEURON i_mem) V_e(t)")]:
        ax.set_xlabel("t [ms]")
        ax.set_ylabel("V_e [µV]")
        ax.set_title(title)
        ax.legend(fontsize=7, ncol=2, loc="best")
        ax.grid(alpha=0.3)
    # Share y-range across the two time panels for direct comparison
    y_combined = np.concatenate([
        (fem["v_e_xt_V"] * 1e6).ravel(), V_e_lsa_resamp.ravel(),
    ])
    ymin, ymax = float(np.min(y_combined)), float(np.max(y_combined))
    pad = 0.05 * (ymax - ymin if ymax > ymin else 1.0)
    for ax in axes[1:]:
        ax.set_ylim(ymin - pad, ymax + pad)

    fig.suptitle("M4 Y-junction passive — FEM-direct V_e vs LSA(NEURON i_mem)", fontsize=11)
    fig.tight_layout()
    out_ve = fig_dir / "m4_y_junction_v_e.png"
    fig.savefig(out_ve, dpi=130, bbox_inches="tight")
    print(f"saved {out_ve}")

    # Tabulate for the results doc
    print()
    print("V_m at t_final:")
    for label, nkey, fem_v in zip(labels, neu_keys, fem["v_m_xt_V"][:, final_idx] * 1e3):
        n_v = neu[nkey][final_idx]
        print(f"  {label:>10s}: NEURON {n_v:7.3f}  FEM {fem_v:7.3f}  Δ {n_v - fem_v:+6.3f} mV")

    print()
    print("V_e at t_final, FEM vs LSA(NEURON i_mem):")
    print(f"  {'r [µm]':>8s}  {'FEM [µV]':>9s}  {'LSA [µV]':>9s}  {'ratio':>6s}")
    for r, fv, lv in zip(radii, fem_final, lsa_final):
        ratio = fv / lv if lv != 0 else float("nan")
        print(f"  {r:8.1f}  {fv:9.3f}  {lv:9.3f}  {ratio:6.2f}")


if __name__ == "__main__":
    main()
