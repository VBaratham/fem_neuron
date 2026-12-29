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


def test_single_uniform_section_is_matched_too():
    """One section, one mechanism: no per-section channels to trigger tags."""
    from fem_neuron._h import _HFacade
    from fem_neuron.config import config

    h = _HFacade()
    soma = h.Section(name="soma")
    soma.L, soma.diam = 10.0, 24.0
    for z in (0.0, 10.0):
        h.pt3dadd(0.0, 0.0, z, 24.0, sec=soma)
    soma.insert("pas")
    soma(0.5).pas.g, soma(0.5).pas.e = 2e-3, -65.0
    stim = h.IClamp(soma(0.5))
    stim.delay, stim.dur, stim.amp = 0.0, 100.0, 0.2
    v = h.Vector().record(soma(0.5)._ref_v)
    h.dt = 0.1
    with config.override({
        "mesh": {"primitive_shape": "polygonal_prism", "ecs_pad_um": 40.0,
                 "h_membrane_um": 4.0, "h_outer_um": 30.0},
        "solver": {"direct_solver": True},
        "bio": {"match_membrane_area": "all"},
    }):
        h.finitialize(-65.0)
        h.continuerun(3.0)
    expected = 0.2e-9 / (2e-3 * np.pi * 24 * 10 * 1e-8) * 1e3
    assert float(np.asarray(v.to_python())[-1]) + 65.0 == pytest.approx(expected, rel=0.05)


def test_straightened_section_keeps_resistance_and_membrane(monkeypatch):
    """match_membrane_area='all': a wiggly dendrite meshed as its chord."""
    from fem_neuron import _h
    from fem_neuron.config import config

    seen = {}

    def fake_run(scenario, **kwargs):
        seen["scenario"] = scenario
        raise RuntimeError("stop before meshing")

    import fem_neuron._validation.cell_compare as cc
    monkeypatch.setattr(cc, "run_fem_cell", fake_run)
    h = _h._HFacade()
    soma, dend = h.Section(name="soma"), h.Section(name="dend")
    dend.connect(soma(1))
    for x in (0.0, 20.0):
        h.pt3dadd(x, 0.0, 0.0, 20.0, sec=soma)
    pts = [(20, 0, 0, 3), (30, 10, 0, 1), (40, 0, 0, 2), (50, 10, 0, 1), (60, 0, 0, 1.5)]
    for p in pts:
        h.pt3dadd(*map(float, p), sec=dend)
    soma.insert("pas")
    dend.insert("hh")
    v = h.Vector().record(dend(0.5)._ref_v)  # noqa: F841
    with config.override({"mesh": {"simplify_pt3d_polyline": True},
                          "bio": {"match_membrane_area": "all"}}):
        h.finitialize(-65.0)
        with pytest.raises(RuntimeError, match="stop before meshing"):
            h.continuerun(0.1)

    p = np.array(pts, dtype=float)
    seg = np.linalg.norm(np.diff(p[:, :3], axis=0), axis=1)
    d = p[:, 3]
    path = seen["scenario"].sections[1]
    assert len(path.points_um) == 2
    chord, (d0, d1) = 40.0, path.diameters_um
    assert chord / (d0 * d1) == pytest.approx(np.sum(seg / (d[:-1] * d[1:])))
    areas = dict(seen["scenario"].membrane_areas_um2)
    assert areas[1] == pytest.approx(np.sum(np.pi * seg * (d[:-1] + d[1:]) / 2))
