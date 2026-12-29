"""compile_mods must not report success when nrnivmodl fails."""
from __future__ import annotations

import os
import stat

import pytest

from fem_neuron.compile_mods import main

MOD = """NEURON { SUFFIX tinyleak  NONSPECIFIC_CURRENT i  RANGE g, e }
UNITS { (mV) = (millivolt) (mA) = (milliamp) (S) = (siemens) }
PARAMETER { g = 0.0001 (S/cm2)  e = -65 (mV) }
ASSIGNED { v (mV)  i (mA/cm2) }
BREAKPOINT { i = g*(v - e) }
"""


@pytest.mark.parametrize("nrnivmodl_rc", [0, 3])
def test_exit_code_follows_nrnivmodl(tmp_path, monkeypatch, nrnivmodl_rc):
    mods, bin_dir = tmp_path / "mods", tmp_path / "bin"
    mods.mkdir()
    bin_dir.mkdir()
    (mods / "tinyleak.mod").write_text(MOD)
    fake = bin_dir / "nrnivmodl"
    fake.write_text(f"#!/bin/sh\nmkdir -p arm64; touch arm64/libnrnmech.dylib\nexit {nrnivmodl_rc}\n")
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    assert (main([str(mods)]) == 0) == (nrnivmodl_rc == 0)
