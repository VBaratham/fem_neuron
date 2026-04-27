"""M4 stage 2: two-section straight-cable equivalence.

Acceptance test for the linear-chain composer: a two-section cable
(sec2.connect(sec1(1.0))) with same diameter must produce the same V_m
trace as a single equivalent cable of length L1 + L2, when both are
driven through the `h` shim.

These tests run an actual FEM simulation, so we mark them slow and
keep the scenarios short (low τ_m, small mesh).
"""

from __future__ import annotations

import numpy as np
import pytest


def _reset_shim_state(h):
    h._sections = []
    h._iclamps = []
    h._vectors = []
    h._v_init = None


def _run_single(h_module, *, L_um, diam, t_stop, v_init, dt=0.5):
    """Run one section L=L_um, V_init=v_init relaxing to E_leak=-70 mV."""
    h = h_module
    _reset_shim_state(h)
    sec = h.Section(name="single")
    sec.L = L_um; sec.diam = diam
    sec.Ra = 100.0; sec.cm = 1.0
    sec.insert("pas")
    for seg in sec:
        seg.pas.g = 1e-4    # S/cm² → R_m = 10000 Ω·cm²
        seg.pas.e = -70.0
    v_proximal = h.Vector().record(sec(0.0)._ref_v)
    v_distal = h.Vector().record(sec(1.0)._ref_v)
    t_vec = h.Vector().record(h._ref_t)
    h.dt = dt
    h.finitialize(v_init)
    h.continuerun(t_stop)
    return (
        np.asarray(t_vec.to_python()),
        np.asarray(v_proximal.to_python()),
        np.asarray(v_distal.to_python()),
    )


def _run_two_section(h_module, *, L1_um, L2_um, diam, t_stop, v_init, dt=0.5):
    """Run two same-diameter sections with sec2.connect(sec1(1.0))."""
    h = h_module
    _reset_shim_state(h)
    sec1 = h.Section(name="sec1")
    sec2 = h.Section(name="sec2")
    for s, L in [(sec1, L1_um), (sec2, L2_um)]:
        s.L = L; s.diam = diam
        s.Ra = 100.0; s.cm = 1.0
        s.insert("pas")
        for seg in s:
            seg.pas.g = 1e-4
            seg.pas.e = -70.0
    sec2.connect(sec1(1.0))
    v_proximal = h.Vector().record(sec1(0.0)._ref_v)
    v_distal = h.Vector().record(sec2(1.0)._ref_v)
    t_vec = h.Vector().record(h._ref_t)
    h.dt = dt
    h.finitialize(v_init)
    h.continuerun(t_stop)
    return (
        np.asarray(t_vec.to_python()),
        np.asarray(v_proximal.to_python()),
        np.asarray(v_distal.to_python()),
    )


@pytest.mark.slow
def test_two_section_relaxation_matches_single():
    """Two same-diameter sections relaxing should match a single equivalent cable."""
    pytest.importorskip("dolfinx")
    pytest.importorskip("CGx")
    from fem_neuron import h

    # τ_m = R_m * C_m = 1 Ω·m² × 0.01 F/m² = 10 ms; relax for ~τ_m
    kwargs = dict(diam=4.0, t_stop=10.0, v_init=-65.0, dt=1.0)
    t_s, v0_s, v1_s = _run_single(h, L_um=200.0, **kwargs)
    t_t, v0_t, v1_t = _run_two_section(h, L1_um=100.0, L2_um=100.0, **kwargs)
    # Time grids should be identical
    np.testing.assert_array_almost_equal(t_s, t_t)
    # V_m at proximal and distal should match closely (single == chain)
    # Allow ~0.5 mV tolerance — the FEM mesh isn't bit-for-bit identical
    # because n_axial heuristic uses round(L/5) for each, and the chain
    # composes to the same total L so it should match exactly. In practice
    # we see <0.1 mV.
    np.testing.assert_allclose(v0_s, v0_t, atol=0.5,
                               err_msg="V_m at proximal end of two-section chain "
                                       "diverges from single cable")
    np.testing.assert_allclose(v1_s, v1_t, atol=0.5,
                               err_msg="V_m at distal end of two-section chain "
                                       "diverges from single cable")


def test_compose_linear_chain_rejects_branched_topology():
    """A branched (Y-junction) topology can't be composed as a linear chain."""
    from fem_neuron import h
    from fem_neuron._h import _try_compose_linear_chain

    _reset_shim_state(h)
    soma = h.Section(name="soma")
    d1 = h.Section(name="d1")
    d2 = h.Section(name="d2")
    for s in (soma, d1, d2):
        s.L = 100.0; s.diam = 4.0
        s.insert("pas")
    d1.connect(soma(1.0))
    d2.connect(soma(1.0))    # branches off the same parent
    chain = _try_compose_linear_chain([soma, d1, d2])
    assert chain is None, "Branched topology should not compose as a linear chain"


def test_compose_linear_chain_rejects_heterogeneous_diameters():
    """Same-diameter is a hard constraint of M4 stage 2."""
    from fem_neuron import h
    from fem_neuron._h import _try_compose_linear_chain

    _reset_shim_state(h)
    a = h.Section(name="a"); b = h.Section(name="b")
    a.L = 100.0; a.diam = 4.0
    b.L = 100.0; b.diam = 8.0   # different diameter
    for s in (a, b):
        s.insert("pas")
    b.connect(a(1.0))
    chain = _try_compose_linear_chain([a, b])
    assert chain is None, "Heterogeneous-diameter chain should be rejected"


def test_compose_linear_chain_two_section_succeeds():
    """A simple 2-section chain with matching params composes cleanly."""
    from fem_neuron import h
    from fem_neuron._h import _try_compose_linear_chain

    _reset_shim_state(h)
    a = h.Section(name="a"); b = h.Section(name="b")
    for s in (a, b):
        s.L = 100.0; s.diam = 4.0
        s.Ra = 100.0; s.cm = 1.0
        s.insert("pas")
        for seg in s:
            seg.pas.g = 1e-4; seg.pas.e = -70.0
    b.connect(a(1.0))
    chain = _try_compose_linear_chain([a, b])
    assert chain is not None
    assert chain.L_total == 200.0
    assert chain.diam == 4.0
    assert chain.sections == [a, b]
    # Position mapping
    assert chain.to_global_x_norm(a, 0.0) == 0.0
    assert chain.to_global_x_norm(a, 1.0) == 0.5
    assert chain.to_global_x_norm(b, 0.0) == 0.5
    assert chain.to_global_x_norm(b, 1.0) == 1.0
