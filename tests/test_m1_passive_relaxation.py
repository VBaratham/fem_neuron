"""M1 acceptance: passive cylinder, V_m relaxes from initial value toward E_leak.

The simplest possible end-to-end test of the FEM stack: no current
injection, no spatial gradient — just a passive membrane with C_m and a
leak. We expect V_m(t) → E_leak as t → ∞ with time constant τ_m = C_m / g_leak.

If this passes, we know:
- our cylinder mesher produces a cgx-loadable XDMF pair
- our PassiveLeak ionic-model subclass is wired into cgx's EMI weak form
- the multiphenicsx + scifem-shim + cgx stack actually solves and
  updates phi_M timestep-to-timestep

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
    from mpi4py import MPI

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
    #   E_leak = -65 mV = -0.065 V
    g_leak = 1.0
    e_leak = -0.070
    phi_m_initial = -0.065  # V
    C_M = 0.01
    sigma_i, sigma_e = 1.0, 0.3
    tau_m = C_M / g_leak  # seconds
    dt = tau_m / 10.0
    n_steps = 30  # → simulate 3 τ_m, V_m should be ~95% of the way to E_leak

    # ---- write YAML config ----
    cfg = {
        "problem_type": "EMI",
        "dt": dt,
        "time_steps": n_steps,
        "physical_constants": {"T": 300, "F": 96485, "R": 8.314},
        "C_M": C_M,
        "sigma_i": sigma_i,
        "sigma_e": sigma_e,
        "mesh_file": str(mesh_path),
        "cell_tag_file": str(mesh_path),
        "facet_tag_file": str(facets_path),
        "tags": {"intra": [1], "extra": 2, "membrane": [4], "boundary": [3]},
        "mesh_conversion_factor": 1e-6,  # micron coords → meter physics
    }
    cfg_path = tmp_path / "passive.yaml"
    with cfg_path.open("w") as f:
        yaml.safe_dump(cfg, f)

    # ---- build problem; bypass add_ionic_model (which whitelists HH/Passive only) ----
    from CGx.EMI.EMIx_problem import ProblemEMI
    from CGx.EMI.EMIx_solver import SolverEMI

    problem = ProblemEMI(str(cfg_path))
    problem.phi_M_init = phi_m_initial  # override default class attr

    leak = PassiveLeak(problem, g_leak=g_leak, e_leak=e_leak)
    problem.ionic_models = []  # clear any auto-attached models
    problem.init_ionic_models([leak])

    solver = SolverEMI(problem, save_xdmfs=False, save_pngs=False)
    solver.solve()

    # ---- read out phi_M at membrane DOFs ----
    # phi_M is a CG1 function on the whole mesh; only DOFs touching a
    # membrane facet have meaningful values. Use the cell-tag boundary as a proxy.
    phi_m_final = problem.phi_M.x.array
    assert np.all(np.isfinite(phi_m_final)), "phi_M went non-finite"

    # We expect the membrane potential to relax toward e_leak. Without current
    # injection or spatial gradient, the steady-state value at all membrane
    # points is exactly e_leak.
    # After 3 τ_m of pure RC: V(t)/V(0) ≈ exp(-3) ≈ 0.05, so V should be
    # within ~5% of e_leak relative to the initial gap (initial − e_leak = 5mV).
    expected_after_3tau = e_leak + (phi_m_initial - e_leak) * np.exp(-n_steps * dt / tau_m)

    # Sample only the values that actually changed (the initial array was set
    # uniformly to phi_M_init; everywhere off-membrane should still be near it).
    changed = np.abs(phi_m_final - phi_m_initial) > 1e-6
    assert changed.any(), "phi_M did not change at all — solver effectively a no-op?"
    moved_to = phi_m_final[changed].mean()

    print(f"\n[M1 passive relaxation]")
    print(f"  initial V_m       = {phi_m_initial * 1000:.3f} mV")
    print(f"  e_leak            = {e_leak * 1000:.3f} mV")
    print(f"  expected V_m(3τ_m) ≈ {expected_after_3tau * 1000:.3f} mV")
    print(f"  observed V_m mean  = {moved_to * 1000:.3f} mV  (over {changed.sum()} DOFs)")
    print(f"  observed V_m range = [{phi_m_final[changed].min()*1000:.3f}, {phi_m_final[changed].max()*1000:.3f}] mV")

    # Loose acceptance for first wire-up: the membrane potential should have
    # moved at least halfway from its initial value toward e_leak. Tightening
    # to RMS error vs. analytic comes in a follow-up.
    halfway = (phi_m_initial + e_leak) / 2.0
    assert moved_to < halfway, (
        f"V_m mean ({moved_to*1000:.3f} mV) did not pass halfway "
        f"({halfway*1000:.3f} mV) toward E_leak ({e_leak*1000:.3f} mV)"
    )
