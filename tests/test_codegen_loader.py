"""Tests for fem_neuron._codegen.nmodl_loader.

Validates the M6 parser layer: that we can pull NEURON's bundled
`hh.mod` and `passive.mod` through `summarize_mod` and that VERBATIM
blocks are rejected up front (per the M6 limitation note).
"""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path

import pytest

from fem_neuron._codegen import parse_mod, summarize_mod


def _modfile_dir() -> Path:
    """Path to the `share/modfile` directory inside the installed NEURON."""
    spec = find_spec("neuron")
    assert spec is not None and spec.origin is not None
    return Path(spec.origin).parent / ".data" / "share" / "modfile"


def test_parse_hh_summary():
    """`hh.mod` summary should expose the canonical HH structure."""
    s = summarize_mod(_modfile_dir() / "hh.mod")

    assert s.suffix == "hh"
    assert s.states == ["m", "h", "n"]
    assert set(s.parameters) == {"gnabar", "gkbar", "gl", "el"}
    assert ("na", ["ena"], ["ina"]) in s.ions
    assert ("k", ["ek"], ["ik"]) in s.ions
    assert s.nonspecific_currents == ["il"]
    assert s.has_breakpoint and s.has_derivative and s.has_initial
    assert not s.has_kinetic and not s.has_verbatim
    assert "rates" in s.procedures
    assert "vtrap" in s.functions


def test_parse_passive_summary():
    """`passive.mod` should be a stateless leak with one nonspecific current."""
    s = summarize_mod(_modfile_dir() / "passive.mod")

    assert s.suffix == "pas"
    assert s.states == []
    assert set(s.parameters) == {"g", "e"}
    assert s.ions == []
    assert s.nonspecific_currents == ["i"]
    assert s.has_breakpoint
    assert not s.has_derivative and not s.has_kinetic


def test_verbatim_is_rejected():
    """VERBATIM blocks must raise NotImplementedError (M6 limitation)."""
    src = """
NEURON { SUFFIX bad }
INITIAL {
  VERBATIM
    int x = 0;
  ENDVERBATIM
}
"""
    with pytest.raises(NotImplementedError, match="VERBATIM"):
        parse_mod(src)
