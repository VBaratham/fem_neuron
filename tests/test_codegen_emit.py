"""Tests for the M6 emitter and the generated hh.py artifact.

Validates that:
- Codegen emits syntactically valid Python from hh.mod.
- The generated module imports without side effects (apart from the
  NMODLHOME path fix).
- The generated PROCEDURE helper `rates` produces textbook HH rate
  values at rest (v = -65 mV, celsius = 6.3°C).
- The generated FUNCTION `vtrap` matches its NMODL definition at the
  branch boundary.
"""

from __future__ import annotations

import ast
import importlib
import sys
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from fem_neuron._codegen import emit_python, extract_spec, parse_mod, write_python


def _hh_mod_path() -> Path:
    spec = find_spec("neuron")
    assert spec is not None and spec.origin is not None
    return Path(spec.origin).parent / ".data" / "share" / "modfile" / "hh.mod"


def test_emit_hh_is_syntactically_valid():
    spec = extract_spec(parse_mod(_hh_mod_path()))
    src = emit_python(spec, _hh_mod_path())
    ast.parse(src)  # raises SyntaxError on failure


def test_emit_eval_handles_leading_unit_factor(tmp_path):
    """Regression for codegen current bug.

    M&S 1996 (and many other) NMODL channels declare their current as

        ina = (1e-4) * gna * (v - ena)

    with a leading numeric factor before the conductance variable.
    Earlier the regex in `_gating_expr_for_ion` matched ``<gvar>*(``
    at the START of the rhs, so it saw ``(1e-4)`` first and returned
    None — causing `_eval` to silently emit ``return self.zero``.

    Caught only after running an M&S j7 simulation and observing zero
    current → V_m flat at rest.
    """
    src_mod = tmp_path / "msstyle.mod"
    src_mod.write_text("""
NEURON {
    SUFFIX msstyle
    USEION na READ ena WRITE ina
    RANGE gbar
}
PARAMETER {
    gbar = 1000 (pS/um2)
    q10 = 2.3
    temp = 23 (degC)
}
ASSIGNED {
    v (mV)
    ena (mV)
    ina (mA/cm2)
    celsius (degC)
    gna (pS/um2)
    minf
    mtau (ms)
    tadj
}
STATE { m }
INITIAL {
    rates(v)
    m = minf
}
BREAKPOINT {
    SOLVE states METHOD cnexp
    gna = tadj * gbar * m
    ina = (1e-4) * gna * (v - ena)
}
DERIVATIVE states {
    rates(v)
    m' = (minf - m) / mtau
}
PROCEDURE rates(v(mV)) {
    tadj = q10^((celsius - temp)/10)
    minf = 1.0 / (1 + exp(-(v + 30)/9))
    mtau = 1.0
}
""")
    spec = extract_spec(parse_mod(src_mod))
    src = emit_python(spec, src_mod)
    # _eval must contain a Na current branch — not just `return self.zero`.
    assert "if name == 'Na':" in src, (
        f"_eval didn't get a Na current branch — leading-factor regex broken.\n"
        f"Generated source:\n{src}"
    )
    assert "self._gbar_si" in src, "Conductance density param not found in _eval"
    # Must reference phi_m_prev — i.e. an actual current expression, not zero.
    assert "p.phi_m_prev" in src


def test_emit_hh_writes_and_imports(tmp_path):
    spec = extract_spec(parse_mod(_hh_mod_path()))
    out = tmp_path / "hh_test.py"
    write_python(spec, _hh_mod_path(), out)
    assert out.exists()

    sys.path.insert(0, str(tmp_path))
    try:
        sys.modules.pop("hh_test", None)
        mod = importlib.import_module("hh_test")
        assert hasattr(mod, "HhGenerated")
        assert hasattr(mod, "rates")
        assert hasattr(mod, "vtrap")
    finally:
        sys.path.remove(str(tmp_path))


def test_generated_rates_match_textbook_hh_at_rest():
    """Generated `rates(v=-65, celsius=6.3)` should match canonical HH values
    to 4 decimal places. These are the values published in Hodgkin-Huxley 1952
    and reproduced by NEURON's hh.mod at the resting potential.
    """
    sys.path.insert(0, str(Path(__file__).parent.parent / "src" / "fem_neuron" / "mechanisms" / "_generated"))
    sys.modules.pop("hh", None)
    try:
        hh = importlib.import_module("hh")
    finally:
        sys.path.pop(0)

    v = np.array([-65.0])
    r = hh.rates(v, celsius=6.3)

    assert r["minf"][0] == pytest.approx(0.0529, abs=1e-4)
    assert r["hinf"][0] == pytest.approx(0.5961, abs=1e-4)
    assert r["ninf"][0] == pytest.approx(0.3177, abs=1e-4)
    # Time constants — match cgx's hand-written HH at celsius=6.3:
    assert r["mtau"][0] == pytest.approx(0.237, abs=1e-2)
    assert r["htau"][0] == pytest.approx(8.516, abs=1e-2)
    assert r["ntau"][0] == pytest.approx(5.459, abs=1e-2)


def test_generated_vtrap_branches():
    """vtrap should switch between Taylor expansion (small x/y) and the full
    formula. Both branches should give continuous values at the boundary.
    """
    sys.path.insert(0, str(Path(__file__).parent.parent / "src" / "fem_neuron" / "mechanisms" / "_generated"))
    sys.modules.pop("hh", None)
    try:
        hh = importlib.import_module("hh")
    finally:
        sys.path.pop(0)

    # Far from the boundary, full formula: vtrap(50, 10) = 50/(exp(5) - 1)
    expected = 50.0 / (np.exp(5.0) - 1.0)
    assert float(hh.vtrap(50.0, 10.0)) == pytest.approx(expected, rel=1e-9)

    # At the boundary (x/y ≈ 0), Taylor expansion: y*(1 - x/y/2) ≈ y - x/2
    x_small = 1e-7
    expected = 10.0 * (1.0 - x_small / 10.0 / 2.0)
    assert float(hh.vtrap(x_small, 10.0)) == pytest.approx(expected, rel=1e-9)
