"""Near-flat tet repair in the branched mesher."""
from __future__ import annotations

import gmsh
import numpy as np

from fem_neuron.mesh.branched import _remove_slivers, _tet_quality


def _signed(x):
    return np.einsum("ij,ij->i", x[:, 1] - x[:, 0],
                     np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]))


def test_flat_tet_between_two_apexes_is_lifted():
    # Square a-b-c-d in z=0, triangulated by diagonal a-c from above and
    # b-d from below; the flat tet a-b-c-d closes the gap between them.
    nodes = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                      [0.5, 0.5, 1], [0.5, 0.5, -1]], dtype=float)
    a, b, c, d, top, bot = range(1, 7)
    tets = [[a, b, c, top], [a, c, d, top], [a, b, d, bot], [b, c, d, bot],
            [a, b, c, d]]
    xyz = nodes[np.array(tets) - 1]
    tets = [t if s > 0 else [t[1], t[0], t[2], t[3]]
            for t, s in zip(tets, _signed(xyz))]
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Verbosity", 0)
        gmsh.model.add("sliver")
        vol = gmsh.model.addDiscreteEntity(3)
        gmsh.model.mesh.addNodes(3, vol, list(range(1, 7)), nodes.ravel().tolist())
        gmsh.model.mesh.addElements(3, vol, [4], [list(range(1, 6))],
                                    [np.ravel(tets).tolist()])
        assert _remove_slivers(gmsh) == (1, 0)
        _, coords, _ = gmsh.model.mesh.getNodes()
        x = coords.reshape(-1, 3)[np.array(tets) - 1]
        assert np.all(_signed(x) > 0)
        assert _tet_quality(x).min() >= 1e-3
        # Only a nudge: no node moved by more than 3% of the tet's size.
        assert np.abs(coords.reshape(-1, 3) - nodes).max() < 0.05
    finally:
        gmsh.finalize()
