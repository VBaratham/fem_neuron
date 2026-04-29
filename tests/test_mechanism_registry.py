"""Tests for the M6.5 prep work: mechanism registry + auto-discovery.

Validates the documented `compile_mods` → auto-discover → `sec.insert`
workflow end-to-end without running a FEM solve. The actual FEM
dispatch on a custom mechanism is exercised by
`experiments/m6_hh_generated_compare.py` (slow; not in the unit suite).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest

from fem_neuron.mechanisms.registry import _Registry, get_registry


def _modfile_dir() -> Path:
    spec = find_spec("neuron")
    assert spec is not None and spec.origin is not None
    return Path(spec.origin).parent / ".data" / "share" / "modfile"


def test_registry_has_pas_and_hh_builtins():
    """`pas` and `hh` are pre-registered as built-in sentinels so the shim
    can detect them and route to the legacy in-tree paths."""
    reg = get_registry()
    assert reg.has("pas")
    assert reg.has("hh")
    assert reg.is_builtin("pas")
    assert reg.is_builtin("hh")


def test_registry_discovery_loads_compile_mods_output(tmp_path: Path):
    """compile_mods → output dir → registry.discover registers the suffix.

    Smoke-tests the full pipeline:
      1. drop hh.mod into a temp dir
      2. run `python -m fem_neuron.compile_mods <tmp>`
      3. point a fresh `_Registry` at the output and check `hh` is loaded
    """
    shutil.copy(_modfile_dir() / "hh.mod", tmp_path / "hh.mod")
    out_dir = tmp_path / "_fem_neuron_generated"

    # Run the CLI as a subprocess to mirror what a user would do.
    result = subprocess.run(
        [sys.executable, "-m", "fem_neuron.compile_mods", str(tmp_path)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, (
        f"compile_mods failed:\nstdout={result.stdout}\nstderr={result.stderr}"
    )
    assert (out_dir / "hh.py").exists()
    assert (out_dir / "__init__.py").exists()

    # Fresh registry (avoid contaminating the singleton with a tmp path).
    reg = _Registry()
    registered = reg.discover([out_dir])
    assert "hh" in registered
    cls = reg.get("hh")
    assert cls is not None
    assert cls.__name__ == "HhGenerated"


def test_sec_insert_rejects_unknown_mechanism():
    """`sec.insert("does_not_exist")` should raise with a pointer to
    `compile_mods`."""
    from fem_neuron import h

    h._sections = []  # reset shim state
    sec = h.Section()
    with pytest.raises(NotImplementedError, match="compile_mods"):
        sec.insert("not_a_real_mechanism_xyzzy")


def test_load_mechanisms_explicit_path(tmp_path: Path):
    """`h.load_mechanisms(path)` should register a generated module that
    auto-discovery wouldn't have found."""
    # Compile hh.mod into tmp_path/_fem_neuron_generated/, far from CWD.
    shutil.copy(_modfile_dir() / "hh.mod", tmp_path / "hh.mod")
    subprocess.run(
        [sys.executable, "-m", "fem_neuron.compile_mods", str(tmp_path)],
        capture_output=True, text=True, check=True,
    )

    from fem_neuron import h

    out_dir = tmp_path / "_fem_neuron_generated"
    registered = h.load_mechanisms(out_dir)
    # `hh` is already a built-in but explicit load should still re-register.
    assert "hh" in registered
