"""M1 acceptance: passive cylinder, V_m relaxes from initial value toward E_leak.

The simplest possible end-to-end test of the FEM stack: no current
injection, no spatial gradient — just a passive membrane with C_m and a
leak. We expect V_m(t) → E_leak as t → ∞ with time constant τ_m = C_m / g_leak.

If this passes, we know:
- our cylinder mesher produces a cgx-loadable XDMF pair
- our PassiveLeak ionic-model subclass is wired into cgx's KNP-EMI weak form
- the multiphenicsx + scifem-shim + cgx stack actually solves and
  updates phi_m timestep-to-timestep

Spatial validation against the analytic cable formula and against NEURON
comes in a follow-up test (with current injection).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml


@pytest.mark.slow
def test_passive_relaxation_cylinder(tmp_path: Path):
    pytest.importorskip("dolfinx")
    pytest.importorskip("CGx")

    from fem_neuron.mesh import cylinder_to_xdmf
    from fem_neuron.mesh.cylinder import CylinderMeshSpec
    from fem_neuron.mechanisms import PassiveLeak

    # ---- mesh ----
    spec = CylinderMeshSpec(
        L_um=200.0, radius_um=2.0, ecs_pad_um=10.0, n_axial=20, n_lateral=8
    )
    mesh_stem = tmp_path / "cyl"
    mesh_path = cylinder_to_xdmf(spec, mesh_stem)
    facets_path = tmp_path / "cyl_facets.xdmf"
    assert mesh_path.exists() and facets_path.exists()

    # ---- physical parameters (SI) ----
    # NEURON-style values converted to SI:
    #   R_m = 10000 Ω·cm² → g_leak = 1/R_m = 1e-4 S/cm² = 1.0 S/m²
    #   C_m = 1 µF/cm² = 0.01 F/m²
    #   E_leak = -70 mV = -0.070 V
    g_leak = 1.0
    e_leak = -0.070
    phi_m_initial = -0.065  # V — start 5 mV away from e_leak
    C_M = 0.01
    tau_m = C_M / g_leak  # seconds
    dt = tau_m / 10.0
    n_steps = 30  # → simulate 3 τ_m, V_m should be ~95% of the way to E_leak

    # ---- write KNP-EMI YAML config ----
    cfg = {
        "problem_type": "KNP-EMI",
        "dt": dt,
        "time_steps": n_steps,
        "physical_constants": {"T": 300, "F": 96485, "R": 8.314},
        "C_M": C_M,
        # cgx prepends `input_dir` (default "./") to mesh paths, which breaks
        # absolute paths. Override input_dir to empty so our absolute paths
        # work as-is.
        "input_dir": "",
        "output_dir": str(tmp_path / "out") + "/",
        "mesh_file": str(mesh_path),
        "cell_tag_file": str(mesh_path),
        # cgx selects ct_name="ct", ft_name="ft" only when mesh==facet path;
        # otherwise it tries to read meshtags named "mesh". Point both at the
        # combined XDMF file (which contains both ct and ft).
        "facet_tag_file": str(mesh_path),
        # cgx's parse_tags allows "intra"/"extra"/"membrane"/"boundary"
        "tags": {"intra": [1], "extra": 2, "membrane": [4], "boundary": [3]},
        "ics_tags": [1],
        "ecs_tags": [2],
        "boundary_tags": [3],
        "membrane_tags": [4],
        "mesh_conversion_factor": 1e-6,  # micron coords → meter physics
        "initial_conditions": {
            "phi_m": phi_m_initial,
            # KNP-EMI requires Na, K, Cl initial concentrations and HH gating
            # variables even when we don't use them. Plausible neuronal values.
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
            "direct": True,
            "output": {
                "save_xdmf": False, "save_cpoints": False,
                "save_pngs": False, "save_dat": False,
            },
        },
    }
    cfg_path = tmp_path / "passive.yaml"
    with cfg_path.open("w") as f:
        yaml.safe_dump(cfg, f)

    # ---- build problem ----
    from CGx.KNPEMI.KNPEMIx_problem import ProblemKNPEMI
    from CGx.KNPEMI.KNPEMIx_solver import SolverKNPEMI

    problem = ProblemKNPEMI(config_file=str(cfg_path))

    # Zero out cgx's default per-ion leak conductances; our PassiveLeak handles
    # all leak current through Cl. (Without this, cgx's HH-style leak would
    # contribute a tiny non-zero current per ion.)
    problem.g_Na_leak.value = 0.0
    problem.g_K_leak.value = 0.0
    problem.g_Cl_leak.value = 0.0

    # Initial conditions + ionic model attachment
    problem.set_initial_conditions()
    leak = PassiveLeak(problem, g_leak=g_leak, e_leak=e_leak, ion_name="Cl")
    problem.init_ionic_models([leak])
    problem.setup_variational_form()

    # Solver — disable verbose KSP output for tests
    problem.solver_config["view_ksp"] = False
    solver = SolverKNPEMI(problem, solver_config=problem.solver_config)
    solver.solve()

    # ---- read out phi_m at MEMBRANE DOFs and check relaxation ----
    # phi_m_prev = phi_i − phi_e is defined on the whole mesh, but only its
    # values at DOFs lying on a membrane facet are physically meaningful.
    # In the bulk, phi_i and phi_e each evolve under the Poisson eqs and
    # their difference is just numerical noise. We average over membrane DOFs.
    import dolfinx
    phi_m_final = problem.phi_m_prev.x.array
    assert np.all(np.isfinite(phi_m_final)), "phi_m went non-finite"

    membrane_facets = problem.boundaries.indices[problem.boundaries.values == 4]
    mem_dim = problem.mesh.topology.dim - 1
    membrane_dofs = dolfinx.fem.locate_dofs_topological(
        problem.phi_m_prev.function_space, mem_dim, membrane_facets
    )
    print(
        f"\n[M1 passive relaxation, KNP-EMI]"
        f"\n  membrane facets: {len(membrane_facets)}; membrane dofs: {len(membrane_dofs)}"
    )
    assert len(membrane_dofs) > 0, "no membrane DOFs located"

    moved_to = phi_m_final[membrane_dofs].mean()
    expected_after_3tau = e_leak + (phi_m_initial - e_leak) * np.exp(
        -n_steps * dt / tau_m
    )

    print(f"  initial V_m       = {phi_m_initial * 1000:.3f} mV")
    print(f"  e_leak            = {e_leak * 1000:.3f} mV")
    print(f"  expected V_m(3τ_m) ≈ {expected_after_3tau * 1000:.3f} mV")
    print(f"  observed V_m mean  = {moved_to * 1000:.3f} mV (membrane only)")
    print(
        f"  observed V_m range = [{phi_m_final[membrane_dofs].min()*1000:.3f}, "
        f"{phi_m_final[membrane_dofs].max()*1000:.3f}] mV"
    )

    # Loose acceptance for first wire-up: V_m should have moved at least
    # halfway from initial toward e_leak. Tighter assertions follow once
    # we add IClamp + spatial cable validation.
    halfway = (phi_m_initial + e_leak) / 2.0
    assert moved_to < halfway, (
        f"V_m mean ({moved_to*1000:.3f} mV) did not pass halfway "
        f"({halfway*1000:.3f} mV) toward E_leak ({e_leak*1000:.3f} mV)"
    )
