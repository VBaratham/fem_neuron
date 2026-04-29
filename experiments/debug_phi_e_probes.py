"""Debug probe-DOF extraction for V_e in the ECS.

Reproduces the M1 IClamp scenario but only runs a few timesteps, then
inspects:
  - Shape of `wh[1][N_ions].function_space.tabulate_dof_coordinates()`
  - Shape of `wh[1][N_ions].x.array`
  - Histogram of phi_e values across the array
  - phi_e values at radial distances 6, 11, 22, 44 µm at z=0

If the probe-DOF extraction is correct, phi_e should monotonically
decay from the membrane (r≈5) outward to the wall (r≈55).
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np

from fem_neuron._validation import CylinderScenario, run_fem


def main():
    scenario = CylinderScenario(
        L_um=1000.0, diam_um=10.0,
        Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
        e_leak_mV=-70.0, v_init_mV=-70.0,
        t_stop_ms=2.0, dt_ms=0.5,                   # super short — just need a few steps
        sample_x_norm=(0.0, 0.5, 1.0),
        I_inj_nA=0.5, inj_x_norm=0.0, inj_extent_norm=0.10,
        n_lateral=10,
        direct_solver=False,
        ecs_pad_um=50.0,
        probe_positions_um=(),                      # we'll extract manually
    )

    with tempfile.TemporaryDirectory(prefix="debug_phi_e_") as tmp:
        # We'll manually replicate the run_fem setup so we can poke at internals.
        from fem_neuron.mesh import cylinder_to_xdmf
        from fem_neuron.mesh.cylinder import CylinderMeshSpec
        from fem_neuron.mechanisms import (
            PassiveLeak,
            apply_intracellular_current_injection,
        )
        from CGx.KNPEMI.KNPEMIx_problem import ProblemKNPEMI
        from fem_neuron._validation.cylinder_compare import (
            _RecordingSolverKNPEMI,
            _PhiMRecorder,
            _locate_membrane_dofs_along_axis,
            _locate_ecs_dofs_at_probes,
        )
        import yaml

        n_axial = int(scenario.L_um / 10.0)
        spec = CylinderMeshSpec(
            L_um=scenario.L_um, radius_um=scenario.radius_um,
            ecs_pad_um=scenario.ecs_pad_um, n_axial=n_axial,
            n_lateral=scenario.n_lateral,
        )
        work = Path(tmp)
        mesh_stem = work / "cyl"
        mesh_path = cylinder_to_xdmf(spec, mesh_stem)

        cfg = {
            "problem_type": "KNP-EMI",
            "dt": scenario.dt_ms * 1e-3,
            "time_steps": 4,
            "physical_constants": {"T": 300, "F": 96485, "R": 8.314},
            "C_M": scenario.C_M_F_per_m2,
            "dirichlet_bcs": True,
            "input_dir": "",
            "output_dir": str(work / "out") + "/",
            "mesh_file": str(mesh_path),
            "cell_tag_file": str(mesh_path),
            "facet_tag_file": str(mesh_path),
            "tags": {"intra": [1], "extra": 2, "membrane": [4], "boundary": [3]},
            "ics_tags": [1], "ecs_tags": [2], "boundary_tags": [3], "membrane_tags": [4],
            "mesh_conversion_factor": 1e-6,
            "initial_conditions": {
                "phi_m": scenario.v_init_V,
                "Na_i": 12.0, "Na_e": 140.0,
                "K_i": 130.0, "K_e": 4.0,
                "Cl_i": 5.0, "Cl_e": 134.0,
                "n": 0.276, "m": 0.0379, "h": 0.688,
            },
            "stimulus": {"conductance": {"g_syn_bar": 0.0}, "a_syn": 1.0, "T_stim": 1.0, "scale": False},
            "solver": {"direct": False, "output": {
                "save_xdmf": False, "save_cpoints": False, "save_pngs": False, "save_dat": False}},
        }
        cfg_path = work / "scenario.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg))

        problem = ProblemKNPEMI(config_file=str(cfg_path))
        problem.g_Na_leak.value = 0.0
        problem.g_K_leak.value = 0.0
        problem.g_Cl_leak.value = 0.0
        problem.set_initial_conditions()

        z_center_m = -scenario.L_um / 2.0 * 1e-6
        half_extent_m = 0.10 * scenario.L_um / 2.0 * 1e-6
        z_lo, z_hi = z_center_m - half_extent_m, z_center_m + half_extent_m
        apply_intracellular_current_injection(
            problem,
            region_predicate=lambda c: (c[2] >= z_lo) & (c[2] <= z_hi),
            I_inj_nA=scenario.I_inj_nA,
        )

        leak = PassiveLeak(problem, g_leak=scenario.g_leak_S_per_m2,
                          e_leak=scenario.e_leak_V, ion_name="Cl")
        problem.init_ionic_models([leak])
        problem.setup_variational_form()
        problem.solver_config["view_ksp"] = False

        sample_dofs = _locate_membrane_dofs_along_axis(
            problem.phi_m_prev.function_space, problem,
            scenario.sample_x_um, radius_um=scenario.radius_um,
        )
        recorder = _PhiMRecorder(problem, sample_dofs, n_steps=4)
        solver = _RecordingSolverKNPEMI(
            problem, solver_config=problem.solver_config, recorder=recorder
        )
        solver.solve()

        # === DIAGNOSTICS ===
        phi_e_func = problem.wh[1][problem.N_ions]
        fs = phi_e_func.function_space
        dof_coords_m = fs.tabulate_dof_coordinates()
        x_array = phi_e_func.x.array

        print()
        print("=" * 72)
        print("phi_e function-space diagnostics")
        print("=" * 72)
        print(f"function_space class: {type(fs).__name__}")
        print(f"tabulate_dof_coordinates shape: {dof_coords_m.shape}")
        print(f"x.array shape: {x_array.shape}")
        print(f"x.array dtype: {x_array.dtype}")
        print(f"  shape match? {dof_coords_m.shape[0] == x_array.shape[0]}")
        print(f"  x.array values: min={x_array.min():.6e}, max={x_array.max():.6e}, "
              f"mean={x_array.mean():.6e}")
        nonzero = x_array[np.abs(x_array) > 1e-15]
        print(f"  nonzero count: {len(nonzero)} / {len(x_array)} "
              f"({100*len(nonzero)/len(x_array):.1f}%)")

        # Check coords range
        for axis, name in zip([0, 1, 2], ["x", "y", "z"]):
            print(f"  {name} range (m): {dof_coords_m[:, axis].min():.6e} "
                  f"to {dof_coords_m[:, axis].max():.6e}")

        # Look at radial distribution at z ~ 0
        z_band = np.abs(dof_coords_m[:, 2]) < 2e-5            # within 20 µm of z=0
        coords_band = dof_coords_m[z_band]
        vals_band = x_array[z_band]
        r_band = np.sqrt(coords_band[:, 0]**2 + coords_band[:, 1]**2) * 1e6
        # sort by r
        order = np.argsort(r_band)
        r_sorted = r_band[order]
        v_sorted = vals_band[order]
        print(f"\nphi_e values at DOFs with |z| < 20 µm, sorted by r:")
        print(f"  r [µm]    phi_e [µV]")
        for i in range(0, len(r_sorted), max(1, len(r_sorted) // 25)):
            print(f"  {r_sorted[i]:8.2f}  {v_sorted[i]*1e6:12.4f}")

        # Try the existing _locate_ecs_dofs_at_probes for a few targets
        targets = np.array([
            [6.0, 0.0, 0.0],
            [11.0, 0.0, 0.0],
            [22.0, 0.0, 0.0],
            [44.0, 0.0, 0.0],
            [54.0, 0.0, 0.0],
        ])
        print(f"\nProbing via _locate_ecs_dofs_at_probes:")
        probe_dofs, probe_xyz_actual_um = _locate_ecs_dofs_at_probes(problem, targets)
        for i, (tgt, dof, actual) in enumerate(zip(targets, probe_dofs, probe_xyz_actual_um)):
            v = x_array[dof] * 1e6
            print(f"  target ({tgt[0]:.1f}, {tgt[1]:.1f}, {tgt[2]:.1f}) µm "
                  f"→ DOF {dof}, snapped to ({actual[0]:.2f}, {actual[1]:.2f}, "
                  f"{actual[2]:.2f}) µm, phi_e = {v:.4f} µV")

        # Compare with dolfinx Function.eval at the SAME 3D positions.
        # eval() routes through the FE basis evaluation rather than DOF
        # indexing, so it should see only ECS-side data.
        print(f"\nProbing via dolfinx Function.eval():")
        import dolfinx
        from dolfinx.geometry import bb_tree, compute_collisions_points, compute_colliding_cells

        targets_m = targets * 1e-6
        bbt = bb_tree(problem.mesh, problem.mesh.topology.dim)
        cell_candidates = compute_collisions_points(bbt, targets_m)
        colliding_cells = compute_colliding_cells(problem.mesh, cell_candidates, targets_m)

        for i, tgt_m in enumerate(targets_m):
            cells_for_pt = colliding_cells.links(i)
            if len(cells_for_pt) == 0:
                print(f"  target {targets[i]} µm: no cell contains this point")
                continue
            cell = cells_for_pt[0]
            v = phi_e_func.eval(tgt_m, [cell])[0]
            # Also peek at phi_i at the same point for sanity
            phi_i_func = problem.wh[0][problem.N_ions]
            v_i = phi_i_func.eval(tgt_m, [cell])[0]
            print(f"  target {targets[i]} µm (cell {cell}): "
                  f"phi_e = {v*1e6:.4f} µV, phi_i = {v_i*1e6:.4f} µV")


if __name__ == "__main__":
    main()
