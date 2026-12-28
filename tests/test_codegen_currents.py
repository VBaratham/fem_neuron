"""Codegen handling of currents cgx can't carry natively, and of the
older NMODL idioms used by M&S / Hay / BBP channel files."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

pytest.importorskip("dolfinx")
pytest.importorskip("CGx")

from fem_neuron._codegen import emit_python, extract_spec, parse_mod, write_python
from tests.test_codegen_per_section import TAG_A, TAG_B, _fake_problem

CA_CHANNEL = """
NEURON {
    SUFFIX cach
    USEION ca READ eca WRITE ica
    RANGE gbar
}
PARAMETER {
    gbar = 0.001 (S/cm2)
    v (mV)
    eca (mV)
}
ASSIGNED { ica (mA/cm2) g (S/cm2) }
STATE { m }
INITIAL { m = 0.5 }
BREAKPOINT {
    SOLVE states METHOD cnexp
    g = gbar*m*m
    ica = g*(v-eca)
}
DERIVATIVE states { m' = (0.5 - m)/1 }
"""

IH_CHANNEL = """
NEURON {
    SUFFIX ihx
    NONSPECIFIC_CURRENT ihcn
    RANGE gIhbar
}
PARAMETER {
    gIhbar = 0.00001 (S/cm2)
    ehcn = -45.0 (mV)
}
ASSIGNED { ihcn (mA/cm2) gIh (S/cm2) }
STATE { m }
INITIAL { m = 0.1 }
BREAKPOINT {
    SOLVE states METHOD cnexp
    gIh = gIhbar*m
    ihcn = gIh*(v-ehcn)
}
DERIVATIVE states { m' = (0.1 - m)/1 }
"""

CA_BUFFER = """
NEURON {
    SUFFIX cabuf
    USEION ca READ ica WRITE cai
    RANGE decay
}
PARAMETER { decay = 80 (ms) }
STATE { cai (mM) }
BREAKPOINT { SOLVE states METHOD cnexp }
DERIVATIVE states { cai' = -(cai - 0.0001)/decay }
"""


def _src(tmp_path, text, name):
    mod = tmp_path / f"{name}.mod"
    mod.write_text(text)
    return extract_spec(parse_mod(mod)), mod


def _load(tmp_path, text, name):
    spec, mod = _src(tmp_path, text, name)
    out = write_python(spec, mod, tmp_path / f"{name}_gen.py")
    s = importlib.util.spec_from_file_location(f"{name}_gen", out)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def test_valueless_parameters_are_not_parameters(tmp_path):
    spec, _ = _src(tmp_path, CA_CHANNEL, "cach")
    names = {p.name for p in spec.parameters}
    assert "gbar" in names
    assert not names & {"v", "eca"}


def test_ca_current_routed_through_carrier_with_fixed_reversal(tmp_path):
    spec, mod = _src(tmp_path, CA_CHANNEL, "cach")
    src = emit_python(spec, mod)
    assert "if name == 'Ca'" not in src  # cgx has no Ca concentration field
    assert "if name == self.nonspecific_carrier:" in src
    assert "getattr(p, '_eca', self.eca)" in src
    assert "eca=132.4579341637009" in src


def test_nonspecific_current_uses_its_own_conductance_and_reversal(tmp_path):
    spec, mod = _src(tmp_path, IH_CHANNEL, "ihx")
    src = emit_python(spec, mod)
    assert "I = I + (self._gIhbar_si*p._ihx_m) * (p.phi_m_prev - self._ehcn_si)" in src
    # And it is linearized-implicit like any gated conductance.
    assert "G = (self._gIhbar_si*p._ihx_m_lhs)" in src


def test_ion_state_is_seeded_and_published(tmp_path):
    module = _load(tmp_path, CA_BUFFER, "cabuf")
    p = _fake_problem()
    models = [module.CabufGenerated(p, tags=(TAG_A,)), module.CabufGenerated(p, tags=(TAG_B,))]
    for m in models:
        m._init()
    dofs = np.concatenate([m._dofs for m in models])
    # No INITIAL block: the ion STATE starts at NEURON's cai default.
    np.testing.assert_allclose(p._cai[dofs], 5e-5)
    np.testing.assert_allclose(p._cabuf_cai.x.array[dofs], 5e-5)
    p._cabuf_cai.x.array[:] = 1e-3
    for m in models:
        m.update_gating_variables()
    assert p._cai.shape == p.phi_m_prev.x.array.shape
    np.testing.assert_allclose(p._cai[dofs], p._cabuf_cai.x.array[dofs])
    assert np.all(p._cai[dofs] < 1e-3)
