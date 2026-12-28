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


def test_per_section_heterogeneous_mechs_dispatch(tmp_path: Path):
    """Y-junction HOC where soma has hh and dendrites have pas only.

    Verifies the shim detects the heterogeneity and builds a
    per-section dispatch list with the correct IonicModel class for
    each section. Doesn't run the FEM solve (slow); the dispatch
    architecture is the load-bearing piece for M&S.
    """
    p = tmp_path / "hetero.hoc"
    p.write_text(textwrap.dedent("""\
        load_file("stdrun.hoc")
        create soma, dend1, dend2
        soma { L=20 diam=10 nseg=1 insert hh gnabar_hh=0.05 }
        dend1 { L=200 diam=10 nseg=5 insert pas g_pas=0.0003 e_pas=-65 }
        dend2 { L=200 diam=10 nseg=5 insert pas g_pas=0.0003 e_pas=-65 }
        connect dend1(0), soma(1)
        connect dend2(0), soma(1)
    """))

    _reset_shim()
    from fem_neuron import h
    h.load_file(p)

    # Heterogeneity: soma has hh, dends have pas — should not be uniform.
    by_name = {s.name: s for s in h._sections}
    assert by_name["soma"]._mechanisms == {"hh"}
    assert by_name["dend1"]._mechanisms == {"pas"}
    assert by_name["dend2"]._mechanisms == {"pas"}

    # Build the per-section dispatch list — what `_continuerun_branched`
    # would do.
    from fem_neuron._h import _build_multi_mech_class_list
    from fem_neuron.mechanisms.passive import PassiveLeak
    from fem_neuron.mechanisms._generated.hh import HhGenerated

    soma_models = _build_multi_mech_class_list(by_name["soma"], h._mech_registry)
    assert len(soma_models) == 1
    assert soma_models[0][0] is HhGenerated
    assert soma_models[0][1]["gnabar"] == pytest.approx(0.05)

    for dend_name in ("dend1", "dend2"):
        dend_models = _build_multi_mech_class_list(
            by_name[dend_name], h._mech_registry,
        )
        assert len(dend_models) == 1
        assert dend_models[0][0] is PassiveLeak
        # Per-section pas params honoured
        assert dend_models[0][1]["g_leak"] == pytest.approx(3.0)   # 0.0003 S/cm² → 3 S/m²
        assert dend_models[0][1]["e_leak"] == pytest.approx(-0.065)  # -65 mV → -0.065 V


def test_per_section_custom_mech_param_kwargs_filter(tmp_path: Path):
    """Verify `_build_multi_mech_class_list` plumbs per-section overrides
    into IonicModel constructor kwargs and filters out NMODL ASSIGNED /
    STATE entries that aren't constructor params.

    We bypass the HOC parser here (it'd need `nrnivmodl` to register
    the suffix with NEURON) and directly populate `sec._mech_params`
    as `_apply_builtin_mech_params` would after a successful HOC
    parse, then call the builder to verify the kwarg shape.
    """
    _reset_shim()
    from fem_neuron import h
    from fem_neuron.mechanisms._generated.hh import HhGenerated
    from fem_neuron._h import _build_multi_mech_class_list

    # Pretend the registry already has "hh_codegen" pointing at HhGenerated.
    # (In real use the suffix matches the .mod file's SUFFIX; here we just
    # need a non-builtin name so the dispatch goes through the custom path.)
    h._mech_registry.register("hh_codegen", HhGenerated)

    sec = h.Section()
    sec.insert("hh_codegen")
    sec._mech_params["hh_codegen"] = {
        # PARAMETER overrides — these should flow through.
        "gnabar": 0.5,
        "gkbar": 0.1,
        # NMODL ASSIGNED / STATE values — psection() returns these too,
        # but they aren't constructor params and must be filtered out.
        "m": 0.05, "h": 0.6, "n": 0.32,
        "minf": 0.05, "mtau": 0.24,
    }

    classes = _build_multi_mech_class_list(sec, h._mech_registry)
    assert len(classes) == 1
    cls, kwargs = classes[0]
    assert cls is HhGenerated
    assert kwargs["gnabar"] == pytest.approx(0.5)
    assert kwargs["gkbar"] == pytest.approx(0.1)
    assert kwargs["time_steps_ODE"] == 25  # default added by builder
    # Non-overridden params (gl, el) shouldn't appear — constructor falls
    # back to its declared defaults.
    assert "gl" not in kwargs
    assert "el" not in kwargs
    # NMODL ASSIGNED/STATE entries must be filtered out.
    for forbidden in ("m", "h", "n", "minf", "mtau"):
        assert forbidden not in kwargs, f"NMODL state {forbidden!r} leaked into kwargs"
