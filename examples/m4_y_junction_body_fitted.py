"""Body-fitted M4 Y-junction comparison: same scenario as
m4_y_junction_compare.py, but the mesh is built via AlphaMeshSwc +
TetGen instead of gmsh OCC boolean-fragment.

Hypothesis: the ~13 mV V_m gap on the branched mesher (with M3.5-grade
pad/h) is mostly the boolean-fuse seam at the branch point. Body-fitted
should drop it toward the ~5 mV "case D" residual (or below).

Geometry (matched to m4_y_junction_compare.py):
  Parent: 200 µm along +z, d=4 µm.
  Daughter1: 200 µm along +x at z=200, d=4 µm.
  Daughter2: 200 µm along -x at z=200, d=4 µm.

Note: AlphaMeshSwc's alpha-wrap rounds off sharp Y-junction corners
slightly. The output cell is therefore a *smoothed* version of the
ideal Y, so we don't expect bit-identical V_m to the branched mesher
even with the seam fix.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np


def write_y_junction_swc(path: Path):
    """Write a Y-junction SWC matching the m4_y_junction_compare geometry.

      parent: (0,0,0) → (0,0,200), d=4
      daughter1: (0,0,200) → (200,0,200), d=4
      daughter2: (0,0,200) → (-200,0,200), d=4
    """
    rows = [
        # id type x y z r parent
        (1, 1,    0.0,  0.0,    0.0, 2.0, -1),    # soma point
        (2, 3,    0.0,  0.0,  200.0, 2.0,  1),    # parent end / daughters' start
        (3, 3,  200.0,  0.0,  200.0, 2.0,  2),    # daughter1
        (4, 3, -200.0,  0.0,  200.0, 2.0,  2),    # daughter2
    ]
    path.write_text(
        "\n".join(" ".join(str(x) for x in r) for r in rows) + "\n"
    )


def run_fem_body_fitted(swc_path: Path, scenario_kwargs: dict, work_dir: Path):
    """Build a body-fitted mesh from `swc_path`, run cgx KNP-EMI, return
    V_m at the requested 3D sample positions over time.

    `scenario_kwargs` mirrors `BranchedScenario` fields except for the
    mesh ones (`sections`, `graded_h_*`, `optimize_netgen`).
    """
    import yaml
    import dolfinx
    from mpi4py import MPI

    from fem_neuron.mesh.body_fitted import (
        BodyFittedMeshSpec, cylinder_body_fitted_to_xdmf,
    )
    from fem_neuron.mechanisms import (
        PassiveLeak, apply_intracellular_current_injection,
    )
    from CGx.KNPEMI.KNPEMIx_problem import ProblemKNPEMI
    from fem_neuron._validation.cylinder_compare import (
        _PhiMRecorder, _RecordingSolverKNPEMI, _locate_ecs_dofs_at_probes,
    )
    from fem_neuron._validation.branched_compare import (
        _locate_membrane_dofs_at_3d_points,
    )

    work_dir = Path(work_dir); work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build the body-fitted mesh.
    bf_spec = BodyFittedMeshSpec(
        swc_path=swc_path,
        ecs_pad_um=scenario_kwargs["ecs_pad_um"],
        h_outer_um=scenario_kwargs["h_outer_um"],
        alpha_fraction=scenario_kwargs.get("alpha_fraction"),
    )
    mesh_path = cylinder_body_fitted_to_xdmf(bf_spec, work_dir / "yj")
    facets_path = work_dir / "yj_facets.xdmf"

    # 2. cgx YAML.
    dt_s = scenario_kwargs["dt_ms"] * 1e-3
    t_stop_ms = scenario_kwargs["t_stop_ms"]
    n_steps = int(round(t_stop_ms / scenario_kwargs["dt_ms"]))
    bc = scenario_kwargs.get("outer_wall_bc", "dirichlet")
    bc_kwargs = (
        {"dirichlet_bcs": True,
         "dirichlet_concentrations_at_wall": scenario_kwargs.get(
             "dirichlet_concentrations_at_wall", False)}
        if bc == "dirichlet" else
        {"dirichlet_bcs": False, "pin_ecs_potential": True}
    )
    cm_uF_cm2 = scenario_kwargs.get("Cm_uF_cm2", 1.0)
    cfg = {
        "problem_type": "KNP-EMI",
        "dt": dt_s, "time_steps": n_steps,
        "physical_constants": {"T": 300, "F": 96485, "R": 8.314},
        "C_M": cm_uF_cm2 * 1e-2,
        **bc_kwargs,
        "input_dir": "",
        "output_dir": str(work_dir / "out") + "/",
        "mesh_file": str(mesh_path), "cell_tag_file": str(mesh_path),
        "facet_tag_file": str(mesh_path),
        "tags": {"intra": [1], "extra": 2, "membrane": [4], "boundary": [3]},
        "ics_tags": [1], "ecs_tags": [2],
        "boundary_tags": [3], "membrane_tags": [4],
        "mesh_conversion_factor": 1e-6,
        "initial_conditions": {
            "phi_m": scenario_kwargs.get("v_init_mV", -70.0) * 1e-3,
            "Na_i": 12.0, "Na_e": 140.0,
            "K_i": 130.0, "K_e": 4.0,
            "Cl_i": 5.0, "Cl_e": 134.0,
            "n": 0.276, "m": 0.0379, "h": 0.688,
        },
        "stimulus": {
            "conductance": {"g_syn_bar": 0.0},
            "a_syn": 1.0, "T_stim": 1.0, "scale": False,
        },
        "solver": {
            "direct": False,
            "output": {"save_xdmf": False, "save_cpoints": False,
                       "save_pngs": False, "save_dat": False},
        },
    }
    cfg_path = work_dir / "scenario.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    problem = ProblemKNPEMI(config_file=str(cfg_path))
    # Passive leak only (zero cgx's per-ion leaks).
    problem.g_Na_leak.value = 0.0
    problem.g_K_leak.value = 0.0
    problem.g_Cl_leak.value = 0.0
    problem.set_initial_conditions()

    # IClamp.
    inj_xyz_m = np.asarray(scenario_kwargs["inj_position_um"]) * 1e-6
    inj_r_m2 = (scenario_kwargs.get("inj_radius_um", 10.0) * 1e-6) ** 2
    def predicate(coords):
        return (
            (coords[0] - inj_xyz_m[0]) ** 2
            + (coords[1] - inj_xyz_m[1]) ** 2
            + (coords[2] - inj_xyz_m[2]) ** 2
        ) <= inj_r_m2
    diag = apply_intracellular_current_injection(
        problem, region_predicate=predicate,
        I_inj_nA=scenario_kwargs["I_inj_nA"],
    )
    print(f"[body_fitted IClamp] {diag['n_cells']} ICS cells, "
          f"V={diag['volume_m3']*1e18:.1f} µm³")

    g_leak = (1.0 / scenario_kwargs.get("Rm_ohm_cm2", 10000.0)) * 1e4   # S/m²
    leak = PassiveLeak(
        problem, g_leak=g_leak,
        e_leak=scenario_kwargs.get("e_leak_mV", -70.0) * 1e-3,
        ion_name="Cl",
    )
    problem.init_ionic_models([leak])
    problem.setup_variational_form()
    problem.solver_config["view_ksp"] = False

    # 3. Sample / probe DOFs.
    sample_xyz = np.asarray(scenario_kwargs["sample_positions_um"], dtype=np.float64)
    sample_dofs, snapped_um = _locate_membrane_dofs_at_3d_points(
        problem.phi_m_prev.function_space, problem, sample_xyz,
    )
    probe_xyz = scenario_kwargs.get("probe_positions_um", ())
    probe_dofs = None; probe_xyz_actual = None
    if probe_xyz:
        probe_xyz_um = np.asarray(probe_xyz, dtype=np.float64)
        probe_dofs, probe_xyz_actual = _locate_ecs_dofs_at_probes(
            problem, probe_xyz_um,
        )

    # 4. Solve.
    recorder = _PhiMRecorder(
        problem, sample_dofs, n_steps, probe_dofs=probe_dofs,
    )
    solver = _RecordingSolverKNPEMI(
        problem, solver_config=problem.solver_config, recorder=recorder,
    )
    solver.solve()
    return {
        "t_s": recorder.t_s.copy(),
        "V_m_xt_V": recorder.v_m_xt_V.copy(),
        "V_e_probe_xt_V": (recorder.V_e_probe_xt_V.copy()
                           if probe_xyz else None),
        "snapped_um": snapped_um,
    }


def run_neuron_y_junction(t_stop_ms=50.0, dt_ms=0.5, I_inj_nA=0.5):
    """NEURON-side Y-junction with same geometry as
    m4_y_junction_compare.build_neuron_y_junction.
    """
    from neuron import h
    h.load_file("stdrun.hoc")
    p = h.Section(name="parent")
    p.L = 200; p.diam = 4; p.Ra = 100; p.cm = 1; p.nseg = 21
    ch1 = h.Section(name="ch1"); ch1.L = 200; ch1.diam = 4
    ch1.Ra = 100; ch1.cm = 1; ch1.nseg = 21
    ch2 = h.Section(name="ch2"); ch2.L = 200; ch2.diam = 4
    ch2.Ra = 100; ch2.cm = 1; ch2.nseg = 21
    ch1.connect(p, 1.0, 0.0); ch2.connect(p, 1.0, 0.0)
    for s in (p, ch1, ch2):
        s.insert("pas")
        for seg in s:
            seg.pas.g = 1e-4; seg.pas.e = -70.0
    h.pt3dclear(sec=p); h.pt3dadd(0.0, 0.0, 0.0, 4.0, sec=p)
    h.pt3dadd(0.0, 0.0, 200.0, 4.0, sec=p)
    h.pt3dclear(sec=ch1); h.pt3dadd(0.0, 0.0, 200.0, 4.0, sec=ch1)
    h.pt3dadd(200.0, 0.0, 200.0, 4.0, sec=ch1)
    h.pt3dclear(sec=ch2); h.pt3dadd(0.0, 0.0, 200.0, 4.0, sec=ch2)
    h.pt3dadd(-200.0, 0.0, 200.0, 4.0, sec=ch2)

    iclamp = h.IClamp(p(0.0))
    iclamp.delay = 0.0; iclamp.dur = t_stop_ms; iclamp.amp = I_inj_nA
    v0 = h.Vector().record(p(0.0)._ref_v)
    v1 = h.Vector().record(p(1.0)._ref_v)
    vm1 = h.Vector().record(ch1(0.5)._ref_v)
    vm2 = h.Vector().record(ch2(0.5)._ref_v)
    vt1 = h.Vector().record(ch1(1.0)._ref_v)
    vt2 = h.Vector().record(ch2(1.0)._ref_v)
    t = h.Vector().record(h._ref_t)
    h.dt = dt_ms; h.finitialize(-70.0); h.continuerun(t_stop_ms)
    return {
        "t_ms": np.asarray(t.to_python()),
        "v_inj":   np.asarray(v0.to_python()),
        "v_branch":np.asarray(v1.to_python()),
        "v_mid1":  np.asarray(vm1.to_python()),
        "v_mid2":  np.asarray(vm2.to_python()),
        "v_tip1":  np.asarray(vt1.to_python()),
        "v_tip2":  np.asarray(vt2.to_python()),
    }


def main():
    swc_path = Path("/tmp/y_junction_m4.swc")
    write_y_junction_swc(swc_path)

    sample_positions_um = (
        (0.0, 2.0, 0.0),       # parent(0)
        (0.0, 2.0, 200.0),     # branch
        (100.0, 2.0, 200.0),   # ch1(0.5)
        (-100.0, 2.0, 200.0),  # ch2(0.5)
        (200.0, 2.0, 200.0),   # ch1(1)
        (-200.0, 2.0, 200.0),  # ch2(1)
    )
    probes_um = tuple(
        (0.0, float(r), 100.0) for r in np.geomspace(6.0, 900.0, 12)
    )
    scen_kwargs = dict(
        Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, e_leak_mV=-70.0, v_init_mV=-70.0,
        t_stop_ms=50.0, dt_ms=0.5,
        I_inj_nA=0.5,
        inj_position_um=(0.0, 0.0, 0.0),
        inj_radius_um=10.0,
        ecs_pad_um=1000.0,
        h_outer_um=100.0,
        sample_positions_um=sample_positions_um,
        probe_positions_um=probes_um,
        outer_wall_bc="dirichlet",
        dirichlet_concentrations_at_wall=False,
    )

    print("Running NEURON ...")
    neu = run_neuron_y_junction(t_stop_ms=50.0, dt_ms=0.5, I_inj_nA=0.5)

    print("Running FEM (body-fitted mesh) ...")
    with tempfile.TemporaryDirectory(prefix="bf_y_") as tmp:
        fem = run_fem_body_fitted(swc_path, scen_kwargs, work_dir=Path(tmp))

    final = -1
    print("\nV_m at t_final:")
    labels = ["parent(0)", "parent(1)", "ch1(0.5)", "ch2(0.5)", "ch1(1)", "ch2(1)"]
    n_keys = ["v_inj", "v_branch", "v_mid1", "v_mid2", "v_tip1", "v_tip2"]
    for i, (lbl, nk) in enumerate(zip(labels, n_keys)):
        nv = neu[nk][final]
        fv = fem["V_m_xt_V"][i, final] * 1e3
        print(f"  {lbl:>10}: NEURON {nv:7.3f}  FEM {fv:7.3f}  Δ {nv-fv:+7.3f} mV")


if __name__ == "__main__":
    main()
