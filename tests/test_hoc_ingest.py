"""Tests for the M6.5 HOC ingest pipeline.

Exercises `h.load_file(path)` end-to-end:
1. Subprocess parses HOC via real NEURON (in a clean process to avoid
   the MPI lifecycle conflict).
2. Shim deserializes into `_Section` / `_IClamp` objects with
   geometry, parent connections, mechanisms, and built-in mech
   parameters honoured.

Doesn't run `continuerun`: the FEM dispatch through multi-mechanism
sections is the next M6.5 slice.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest


def _hoc_single_section(tmp_path: Path) -> Path:
    p = tmp_path / "single.hoc"
    p.write_text(textwrap.dedent("""\
        load_file("stdrun.hoc")

        create soma
        soma {
            L = 20
            diam = 20
            Ra = 100
            cm = 1
            nseg = 1
            insert hh
            insert pas
            g_pas = 0.0001
            e_pas = -65
        }

        objref clamp
        soma {
            clamp = new IClamp(0.5)
            clamp.del = 0
            clamp.dur = 20
            clamp.amp = 0.5
        }

        celsius = 37
        dt = 0.025
        v_init = -65
        tstop = 20
    """))
    return p


def _hoc_y_junction(tmp_path: Path) -> Path:
    p = tmp_path / "y.hoc"
    p.write_text(textwrap.dedent("""\
        load_file("stdrun.hoc")

        create soma, dend1, dend2
        soma { L=20 diam=20 nseg=1 insert hh }
        dend1 { L=200 diam=2 nseg=5 insert pas g_pas=0.0003 e_pas=-65 }
        dend2 { L=200 diam=2 nseg=5 insert pas g_pas=0.0003 e_pas=-65 }

        connect dend1(0), soma(1)
        connect dend2(0), soma(1)

        celsius = 37
        v_init = -65
    """))
    return p


def _reset_shim():
    """Clear shim state so each test starts clean."""
    from fem_neuron import h
    h._sections = []
    h._iclamps = []
    h._vectors = []
    h._v_init = None


def test_load_file_single_section(tmp_path: Path):
    _reset_shim()
    from fem_neuron import h

    h.load_file(_hoc_single_section(tmp_path))

    assert len(h._sections) == 1
    sec = h._sections[0]
    assert sec.name == "soma"
    assert sec.L == 20.0
    assert sec.diam == 20.0
    assert sec.Ra == 100.0
    assert sec.cm == 1.0
    assert sec.nseg == 1
    assert sec._mechanisms == {"hh", "pas"}
    assert sec._pas_g == pytest.approx(0.0001)
    assert sec._pas_e == pytest.approx(-65.0)
    assert sec._hh["gnabar"] == pytest.approx(0.12)
    assert sec._hh["gkbar"] == pytest.approx(0.036)
    assert sec._hh["gl"] == pytest.approx(0.0003)

    assert len(h._iclamps) == 1
    ic = h._iclamps[0]
    assert ic.delay == 0.0
    assert ic.dur == 20.0
    assert ic.amp == 0.5
    assert ic._segment.x == 0.5

    assert h.dt == pytest.approx(0.025)
    assert h._v_init == pytest.approx(-65.0)


def test_load_file_y_junction_parent_connections(tmp_path: Path):
    _reset_shim()
    from fem_neuron import h

    h.load_file(_hoc_y_junction(tmp_path))

    assert len(h._sections) == 3
    by_name = {s.name: s for s in h._sections}
    assert set(by_name.keys()) == {"soma", "dend1", "dend2"}

    soma = by_name["soma"]
    dend1 = by_name["dend1"]
    dend2 = by_name["dend2"]

    assert soma._parent_section is None
    assert dend1._parent_section is soma
    assert dend1._parent_x == pytest.approx(1.0)
    assert dend2._parent_section is soma
    assert dend2._parent_x == pytest.approx(1.0)

    assert dend1.nseg == 5
    assert dend1._pas_g == pytest.approx(0.0003)
    assert "hh" in soma._mechanisms


def test_load_file_stdrun_is_noop(tmp_path: Path):
    """`stdrun.hoc` shouldn't trigger a subprocess (it's NEURON's own
    run-control library and a no-op for us)."""
    _reset_shim()
    from fem_neuron import h
    h.load_file("stdrun.hoc")
    assert len(h._sections) == 0
