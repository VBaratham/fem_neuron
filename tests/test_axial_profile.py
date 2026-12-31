"""bio.match_axial_profile: a straightened section's pinch still counts."""
from __future__ import annotations

import numpy as np
import pytest

from fem_neuron.mesh.axial_profile import conductivity_profile

# 60 µm dendrite, 2 µm wide, pinched to 0.4 µm near its start.
PINCHED = [(10.0, 2.0), (20.0, 2.0), (22.0, 0.4), (26.0, 0.4), (28.0, 2.0), (70.0, 2.0)]


def test_profile_reproduces_the_traced_resistance():
    pts = np.array([(x, 0, 0) for x, _ in PINCHED], float)
    d = np.array([w for _, w in PINCHED])
    chord_d = np.array([1.0, 1.0])
    edges, f = conductivity_profile(pts, d, pts[[0, -1]], chord_d, bin_um=1.0)
    r_mesh = np.cumsum(np.diff(edges) * 60.0 / 1.0**2 / f)
    s = pts[:, 0] - 10.0
    r_true = np.cumsum(np.diff(s) / (d[:-1] * d[1:]))
    # before the pinch, after it, and at the end
    got = np.interp([10.0, 18.0, 60.0], edges[1:] * 60.0, r_mesh)
    np.testing.assert_allclose(got, r_true[[0, 3, 4]], rtol=1e-6)


def _run(h, match=None):
    """V_m (mV) along the dendrite at 5 ms of 0.05 nA into the soma."""
    soma, dend = h.Section(name="soma"), h.Section(name="dend")
    dend.connect(soma(1), 0) if match is None else dend.connect(soma(1))
    for x in (0.0, 10.0):
        h.pt3dadd(x, 0.0, 0.0, 10.0, sec=soma)
    for x, w in PINCHED:
        h.pt3dadd(x, 0.0, 0.0, w, sec=dend)
    dend.nseg = 31
    for sec in (soma, dend):
        sec.Ra, sec.cm = 100.0, 1.0
        sec.insert("pas")
        for seg in sec:
            seg.pas.g, seg.pas.e = (1e-3 if sec is soma else 5e-3), -65.0
    stim = h.IClamp(soma(0.5))
    stim.delay, stim.dur, stim.amp = 0.0, 100.0, 0.05
    vs = [h.Vector().record(dend(x)._ref_v) for x in (0.05, 0.5, 0.9)]
    h.dt = 0.05
    h.finitialize(-65.0)
    h.continuerun(5.0)
    return np.array([np.asarray(v.to_python())[-1] for v in vs]) + 65.0


@pytest.mark.parametrize("shift", [0.0, 0.4, 0.7])
def test_current_does_not_leak_past_a_short_pinch(monkeypatch, shift):
    neuron = pytest.importorskip("neuron")
    neuron.h.load_file("stdrun.hoc")
    monkeypatch.setitem(globals(), "PINCHED", [
        (10.0, 1.0), (30.0 + shift, 1.0), (30.5 + shift, 0.07),
        (34.5 + shift, 0.07), (35.0 + shift, 1.0), (80.0, 1.0)])
    np.testing.assert_allclose(_fem(True), _run(neuron.h), rtol=0.05)


def _fem(match: bool, membrane: bool = False):
    from fem_neuron._h import _HFacade
    from fem_neuron.config import config
    with config.override({
        "mesh": {"primitive_shape": "polygonal_prism", "simplify_pt3d_polyline": True,
                 "ecs_pad_um": 60.0, "h_membrane_um": 1.0, "h_outer_um": 40.0},
        "solver": {"direct_solver": True, "reuse_lhs_matrix": True},
        "bio": {"match_membrane_area": "all", "match_axial_profile": match,
                "match_membrane_profile": membrane},
    }):
        return _run(_HFacade(), match)


def test_pinched_dendrite_matches_neuron():
    # soma and dendrite share one mechanism (pas) with different g, which
    # also has to survive the shim's single-mechanism shortcut.
    neuron = pytest.importorskip("neuron")
    neuron.h.load_file("stdrun.hoc")
    ref = _run(neuron.h)
    on, off = _fem(True), _fem(False)
    print("NEURON", ref, "FEM", on, "FEM, total resistance only", off)
    assert np.abs(on - ref).max() < 0.5 * np.abs(off - ref).max()
    np.testing.assert_allclose(on, ref, rtol=0.08)


def test_membrane_sits_where_it_was_traced(monkeypatch):
    # Thin for half its length, then thick: most membrane is far from the soma.
    neuron = pytest.importorskip("neuron")
    neuron.h.load_file("stdrun.hoc")
    monkeypatch.setitem(globals(), "PINCHED", [
        (10.0, 2.0), (12.0, 0.6), (45.0, 0.6), (48.0, 3.0), (68.0, 3.0), (70.0, 0.6)])
    ref = _run(neuron.h)
    on, off = _fem(True, membrane=True), _fem(True)
    print("NEURON", ref, "FEM", on, "FEM, membrane along the taper", off)
    assert np.abs(on - ref).max() < 0.5 * np.abs(off - ref).max()
    np.testing.assert_allclose(on, ref, rtol=0.05)
