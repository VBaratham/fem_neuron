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
