"""V_e is read at the probe, not at the nearest mesh point."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(scope="module")
def problem():
    """4-µm box mesh, x < 4 µm "inside the cell", phi_e linear in x, y, z."""
    import dolfinx
    from mpi4py import MPI
    mesh = dolfinx.mesh.create_box(
        MPI.COMM_WORLD, [np.zeros(3), np.full(3, 20e-6)], [5, 5, 5])
    n = mesh.topology.index_map(3).size_local
    cells = np.arange(n, dtype=np.int32)
    mid = dolfinx.mesh.compute_midpoints(mesh, 3, cells)
    tags = dolfinx.mesh.meshtags(mesh, 3, cells, np.where(mid[:, 0] < 4e-6, 1, 2).astype(np.int32))
    phi = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("Lagrange", 1)))
    phi.interpolate(lambda x: 1.0 + 1e5 * x[0] - 2e5 * x[1] + 3e5 * x[2])
    return SimpleNamespace(mesh=mesh, subdomains=tags, N_ions=0, wh=(None, [phi]))


def _read(problem, xyz):
    from fem_neuron._validation.recording import _ecs_probe_interpolation
    dofs, w, at = _ecs_probe_interpolation(problem, np.array(xyz, float))
    return np.sum(problem.wh[1][0].x.array[dofs] * w, axis=1), at


def test_linear_field_is_read_exactly_between_mesh_points(problem):
    xyz = np.array([[5.3, 7.7, 9.1], [13.9, 2.2, 18.6], [8.0, 8.0, 8.0]])
    v, at = _read(problem, xyz)
    np.testing.assert_allclose(v, 1.0 + 0.1 * xyz[:, 0] - 0.2 * xyz[:, 1] + 0.3 * xyz[:, 2])
    np.testing.assert_allclose(at, xyz)


def test_probe_inside_the_cell_reads_the_nearest_ecs_point(problem, capsys):
    v, at = _read(problem, [[1.0, 8.2, 11.9]])
    np.testing.assert_allclose(at, [[4.0, 8.0, 12.0]], atol=1e-9)
    np.testing.assert_allclose(v, 1.0 + 0.4 - 1.6 + 3.6)
    assert "not in the extracellular space" in capsys.readouterr().out
