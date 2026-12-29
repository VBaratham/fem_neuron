"""A somatic IClamp must not leak into attached thin sections."""
from __future__ import annotations

import numpy as np
import pytest


def test_axon_charges_like_neuron():
    """23.6 µm soma, 25 µm initial segment, 300 µm "myelin" (0.04 µF/cm²).

    Reference depolarizations are NEURON 9's at t = 0.6 ms for the same
    sections (Ra 100, nseg 1/5/31, dt 0.05, 1 nA from 0.1 ms). The clamp
    used to fill a sphere around the soma, axon included, which cut the
    drop along the myelin from 14.6 to 4.4 mV; it also started one step
    (7.6 mV) early.
    """
    from fem_neuron._h import _HFacade
    from fem_neuron.config import config

    h = _HFacade()
    soma, iseg, my = (h.Section(name=n) for n in ("soma", "iseg", "my"))
    iseg.connect(soma(0.5))
    my.connect(iseg(1))
    for sec, p, q, d, cm in (
        (soma, (0, 0, 0), (0, 0, 10.5), 23.6, 0.75),
        (iseg, (0, 11.3, 5.25), (0, 36.3, 5.25), 0.787, 0.75),
        (my, (0, 36.3, 5.25), (0, 336.3, 5.25), 0.83, 0.04),
    ):
        for c in (p, q):
            h.pt3dadd(*map(float, c), d, sec=sec)
        sec.Ra, sec.cm = 100.0, cm
        sec.insert("pas")
        sec(0.5).pas.g, sec(0.5).pas.e = 1e-9, -70.0
    my.insert("hh")     # silent; selects per-section membrane tags
    hh = my(0.5).hh
    hh.gnabar, hh.gkbar, hh.gl = 0.0, 0.0, 0.0
    stim = h.IClamp(soma(0.5))
    stim.delay, stim.dur, stim.amp = 0.1, 100.0, 1.0
    vecs = [h.Vector().record(s(x)._ref_v)
            for s, x in ((soma, 0.5), (iseg, 0.5), (my, 0.02), (my, 0.25), (my, 0.95))]
    h.dt = 0.05
    with config.override({
        "mesh": {"primitive_shape": "polygonal_prism", "ecs_pad_um": 200.0,
                 "h_membrane_um": 3.0, "h_outer_um": 100.0},
        "solver": {"direct_solver": True},
        "bio": {"match_membrane_area": "all"},
    }):
        h.finitialize(-70.0)
        h.continuerun(0.6)
    v = np.array([v.to_python()[-1] for v in vecs]) + 70.0
    assert v == pytest.approx([76.364, 73.790, 71.733, 66.620, 59.194], abs=0.8)
