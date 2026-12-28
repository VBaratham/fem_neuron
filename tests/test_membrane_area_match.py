"""bio.match_membrane_area: soma end caps shouldn't count as membrane."""
from __future__ import annotations

import numpy as np
import pytest


def _soma_response(match: str) -> float:
    """Depolarization (mV) after 3 ms of 0.2 nA into a short fat soma."""
    from fem_neuron._h import _HFacade
    from fem_neuron.config import config

    h = _HFacade()
    soma, axon = h.Section(name="soma"), h.Section(name="axon")
    axon.connect(soma(1))
    soma.L, soma.diam, axon.L, axon.diam = 10.0, 24.0, 10.0, 3.0
    for x, z in ((0.0, 0.0), (0.0, 10.0)):
        h.pt3dadd(x, 0.0, z, 24.0, sec=soma)
    for z in (10.0, 20.0):
        h.pt3dadd(0.0, 0.0, z, 3.0, sec=axon)
    for sec, g in ((soma, 2e-3), (axon, 1e-3)):   # soma tau = 0.5 ms
        sec.insert("pas")
        sec(0.5).pas.g, sec(0.5).pas.e = g, -65.0
    # Silent hh: a different mechanism set selects per-section dispatch.
    axon.insert("hh")
    hh = axon(0.5).hh
    hh.gnabar, hh.gkbar, hh.gl = 0.0, 0.0, 0.0
    stim = h.IClamp(soma(0.5))
    stim.delay, stim.dur, stim.amp = 0.0, 100.0, 0.2
    v = h.Vector().record(soma(0.5)._ref_v)
    h.dt = 0.1
    with config.override({
        "mesh": {"primitive_shape": "polygonal_prism", "ecs_pad_um": 40.0,
                 "h_membrane_um": 4.0, "h_outer_um": 30.0},
        "solver": {"direct_solver": True},
        "bio": {"match_membrane_area": match},
    }):
        h.finitialize(-65.0)
        h.continuerun(3.0)
    return float(np.asarray(v.to_python())[-1]) + 65.0


def test_soma_caps_removed_from_membrane_load():
    # Steady state: I / (g_soma A_soma + g_axon A_axon).
    lateral = 2e-3 * np.pi * 24 * 10 + 1e-3 * np.pi * 3 * 10
    expected = 0.2e-9 / (lateral * 1e-8) * 1e3
    assert _soma_response("soma") == pytest.approx(expected, rel=0.05)
    # Uncorrected, both 24 µm caps leak too.
    caps = 2e-3 * 2 * np.pi * 12**2
    assert _soma_response("off") == pytest.approx(expected * lateral / (lateral + caps), rel=0.05)
