"""Smoke tests: package imports, `h` exists, unimplemented attrs error cleanly,
and the FEM stack (dolfinx + gmsh) can do a trivial Poisson solve."""

from __future__ import annotations

import pytest


def test_import_h():
    from fem_neuron import h
    assert h is not None


def test_unimplemented_attribute_message():
    """Accessing an attr that's not on the shim should raise NotImplementedError
    with a pointer to PROJECT_PLAN, via `__getattr__`. We pick `NetCon` which is
    M7 territory and not implemented yet.
    """
    from fem_neuron import h
    with pytest.raises(NotImplementedError, match="PROJECT_PLAN"):
        h.NetCon


def test_fem_stack_trivial_poisson():
    """Solve -Δu = 1 on a unit interval with u=0 on both ends.

    Confirms the FEniCSx + UFL + PETSc stack is wired up. The exact solution
    is u(x) = 0.5 * x * (1 - x); we just check the solver runs and the max
    value is in the right ballpark (0.125)."""
    import numpy as np
    from mpi4py import MPI
    from petsc4py import PETSc
    import dolfinx
    import dolfinx.fem
    import dolfinx.fem.petsc
    import dolfinx.mesh
    import ufl

    mesh = dolfinx.mesh.create_unit_interval(MPI.COMM_WORLD, 32)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))

    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    f = dolfinx.fem.Constant(mesh, PETSc.ScalarType(1.0))
    a = ufl.dot(ufl.grad(u), ufl.grad(v)) * ufl.dx
    L = f * v * ufl.dx

    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim - 1, tdim)
    boundary_facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
    boundary_dofs = dolfinx.fem.locate_dofs_topological(V, tdim - 1, boundary_facets)
    bc = dolfinx.fem.dirichletbc(PETSc.ScalarType(0.0), boundary_dofs, V)

    problem = dolfinx.fem.petsc.LinearProblem(
        a, L, bcs=[bc], petsc_options={"ksp_type": "preonly", "pc_type": "lu"}
    )
    uh = problem.solve()
    u_max = float(np.max(uh.x.array))
    # Exact peak is 1/8 = 0.125 at x=0.5.
    assert abs(u_max - 0.125) < 1e-3, f"got u_max={u_max}, expected ≈0.125"
