"""V_e on the mesher's ECS against an exact answer.

A known current leaves a cable's membrane uniformly; the outer walls hold
the exact potential, so any error is the mesh's. Before ``h_outer`` was
enforced past ``grade_distance``, real cells recovered only 40-80%.
"""
from __future__ import annotations

import meshio
import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from fem_neuron.config import config
from fem_neuron.mesh.branched import (
    TAG_ECS, TAG_MEMBRANE, BranchedMeshSpec, SectionPath, cylinder_branched_to_xdmf,
)


def _tagged(mesh, kind):
    blocks = [(c.data, d) for c, d in zip(mesh.cells, mesh.cell_data["gmsh:physical"])
              if c.type == kind]
    return np.vstack([b[0] for b in blocks]), np.concatenate([b[1] for b in blocks])


def test_known_current_far_field(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    monkeypatch.delenv("FEM_NEURON_MESH_CACHE_DISABLE", raising=False)
    monkeypatch.setenv("FEM_NEURON_MESH_CACHE", str(cache))
    h_outer = 60.0
    spec = BranchedMeshSpec(
        sections=[
            SectionPath(points_um=np.array([[0.0, 0, 0], [0, 0, 60]]), diameter_um=4.0),
            SectionPath(points_um=np.array([[0.0, 0, 60], [50, 0, 90]]), diameter_um=3.0),
        ],
        ecs_pad_um=400.0, h_membrane_um=2.0, h_outer_um=h_outer, grade_distance_um=100.0,
    )
    with config.override({"mesh": {"primitive_shape": "polygonal_prism"}}):
        cylinder_branched_to_xdmf(spec, tmp_path / "branched")
    m = meshio.read(next(cache.rglob("*.msh")))
    P = m.points
    tets, tet_tags = _tagged(m, "tetra")
    tris, tri_tags = _tagged(m, "triangle")
    T, mem = tets[tet_tags == TAG_ECS], tris[tri_tags == TAG_MEMBRANE]

    edges = np.linalg.norm(P[T][:, [0, 0, 0, 1, 1, 2]] - P[T][:, [1, 2, 3, 2, 3, 3]], axis=2)
    assert np.percentile(edges.max(axis=1), 99) < 2.5 * h_outer

    # P1 Laplace, sigma = 1.
    D = (P[T][:, 1:] - P[T][:, :1])
    inv = np.linalg.inv(D)
    g = np.concatenate([-inv.sum(2, keepdims=True), inv], axis=2)
    K = np.einsum("nki,nkj->nij", g, g) * (np.abs(np.linalg.det(D)) / 6)[:, None, None]
    n = len(P)
    A = coo_matrix((K.ravel(), (np.repeat(T, 4, axis=1).ravel(),
                                np.tile(T, (1, 4)).ravel())), shape=(n, n)).tocsr()
    area = 0.5 * np.linalg.norm(np.cross(P[mem[:, 1]] - P[mem[:, 0]],
                                         P[mem[:, 2]] - P[mem[:, 0]]), axis=1)
    current, centers = area / area.sum(), P[mem].mean(axis=1)

    def exact(x):
        r = np.linalg.norm(x[:, None] - centers[None], axis=2)
        return (current / (4 * np.pi * r)).sum(axis=1)

    b = np.zeros(n)
    for k in range(3):
        np.add.at(b, mem[:, k], current / 3)
    lo, hi = P.min(axis=0), P.max(axis=0)
    wall = ((np.abs(P - lo) < 1e-3) | (np.abs(P - hi) < 1e-3)).any(axis=1)
    used = np.zeros(n, bool)
    used[T] = True
    u = np.zeros(n)
    u[wall] = exact(P[wall])
    free = np.where(used & ~wall)[0]
    u[free] = spsolve(A[free][:, free].tocsc(), (b - A @ u)[free])

    dist = np.linalg.norm(P[:, None] - centers[None, ::20], axis=2).min(axis=1)
    probes = np.where(used & ~wall & (dist > 20) & (dist < 200))[0]
    assert len(probes) > 100
    assert np.median(u[probes] / exact(P[probes])) == pytest.approx(1.0, abs=0.05)
