"""Fused neighbours show up as closed loops in the ICS mesh."""
from __future__ import annotations

import gmsh
import numpy as np
import pytest

from fem_neuron.mesh.branched import _count_ics_loops


@pytest.mark.parametrize("shape, loops", [("box", 0), ("torus", 1), ("two_boxes", 0)])
def test_count_ics_loops(shape, loops):
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Verbosity", 1)
        gmsh.model.add(shape)
        occ = gmsh.model.occ
        if shape == "torus":
            occ.addTorus(0, 0, 0, 5, 1)
        else:
            occ.addBox(0, 0, 0, 1, 1, 1)
            if shape == "two_boxes":
                occ.addBox(3, 0, 0, 1, 1, 1)
        occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", 0.8)
        gmsh.model.mesh.generate(3)
        tets = gmsh.model.mesh.getElementsByType(4)[1].reshape(-1, 4).astype(np.int64)
    finally:
        gmsh.finalize()
    assert _count_ics_loops(tets) == loops
