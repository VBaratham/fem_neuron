"""V_e line sources of sections without 3D points sit on their parent."""
from __future__ import annotations

import subprocess
import sys

CODE = """
from neuron import h
from fem_neuron.recording import record_v_e
soma, axon = h.Section(name="soma"), h.Section(name="axon")
h.pt3dclear(sec=soma)
h.pt3dadd(100.0, 0.0, 0.0, 10.0, sec=soma)
h.pt3dadd(120.0, 0.0, 0.0, 10.0, sec=soma)
axon.L, axon.diam = 30, 1
axon.connect(soma(1))
rec = record_v_e(h, ((0.0, 50.0, 0.0),))
start = rec.seg_endpoints_um[-1][0]
assert abs(start - [120.0, 0.0, 0.0]).max() < 1e-3, start
"""


def test_sections_without_points_are_placed_on_the_parent():
    # NEURON in its own process: it clashes with the FEM's MPI lifecycle.
    r = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
