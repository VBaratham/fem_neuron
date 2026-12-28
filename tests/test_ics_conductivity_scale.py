"""bio.axial_conductivity_scale must not touch the extracellular space."""
from __future__ import annotations

import numpy as np
import pytest


def _v_e(scale: float) -> float:
    from fem_neuron._h import _HFacade
    from fem_neuron.config import config
    from fem_neuron.recording import record_v_e

    h = _HFacade()
    soma, axon = h.Section(name="soma"), h.Section(name="axon")
    axon.connect(soma(1))
    soma.L, soma.diam, axon.L, axon.diam = 20.0, 20.0, 40.0, 6.0
    for sec, z0, z1, d in ((soma, 0.0, 20.0, 20.0), (axon, 20.0, 60.0, 6.0)):
        h.pt3dadd(0.0, 0.0, z0, d, sec=sec)
        h.pt3dadd(0.0, 0.0, z1, d, sec=sec)
        sec.insert("pas")
        sec(0.5).pas.g, sec(0.5).pas.e = 1e-3, -65.0
    stim = h.IClamp(soma(0.5))
    stim.delay, stim.dur, stim.amp = 0.0, 100.0, 1.0
    v = h.Vector().record(soma(0.5)._ref_v)  # noqa: F841 (needed to sample)
    rec = record_v_e(h, ((20.0, 0.0, 10.0),))
    h.dt = 0.1
    with config.override({
        "mesh": {"primitive_shape": "polygonal_prism", "ecs_pad_um": 80.0,
                 "h_membrane_um": 4.0, "h_outer_um": 40.0},
        "solver": {"direct_solver": True},
        "bio": {"axial_conductivity_scale": scale},
    }):
        h.finitialize(-65.0)
        h.continuerun(1.0)
    return float(np.ravel(rec.read())[-1])


def test_v_e_independent_of_ics_scale():
    # Nearly isopotential cell: the membrane current, hence V_e, is set
    # by the clamp. Scaling the ECS too would double V_e.
    full, half = _v_e(1.0), _v_e(0.5)
    assert abs(full) > 0.05
    assert half == pytest.approx(full, rel=0.1)
