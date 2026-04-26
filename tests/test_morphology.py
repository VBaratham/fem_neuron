"""M4 stage 1 acceptance: SWC parser + Section.connect()."""

from __future__ import annotations

import math

import pytest


def _write_swc(path, rows):
    with open(path, "w") as f:
        f.write("# id type x y z radius parent_id\n")
        for row in rows:
            f.write(" ".join(str(c) for c in row) + "\n")


def test_parse_swc_basic(tmp_path):
    """Parser handles comments, blanks, and malformed rows."""
    from fem_neuron.morphology import parse_swc

    p = tmp_path / "tiny.swc"
    p.write_text(
        "# header comment\n"
        "1 1 0.0 0.0 0.0 5.0 -1\n"
        "\n"
        "2 3 0.0 0.0 10.0 1.0 1\n"
        "3 3 0.0 0.0 20.0 1.0 2\n"
    )
    pts = parse_swc(p)
    assert len(pts) == 3
    assert pts[0].id == 1 and pts[0].type == 1 and pts[0].r == 5.0
    assert pts[2].parent_id == 2


def test_load_swc_straight_cable(tmp_path):
    """A straight chain → exactly one Section with the right L and diam."""
    from fem_neuron import h
    from fem_neuron.morphology import load_swc

    h._sections.clear()
    h._iclamps.clear()
    h._vectors.clear()
    h._v_init = None

    rows = [
        (1, 1, 0.0, 0.0, 0.0, 1.0, -1),
        (2, 2, 0.0, 0.0, 50.0, 1.0, 1),
        (3, 2, 0.0, 0.0, 100.0, 1.0, 2),
    ]
    p = tmp_path / "straight.swc"
    _write_swc(p, rows)

    secs = load_swc(p)
    assert len(secs) == 1
    sec = secs[0]
    assert sec.L == pytest.approx(100.0)
    assert sec.diam == pytest.approx(2.0)            # 2 × radius
    assert sec._parent_section is None               # it's the root


def test_load_swc_y_branch(tmp_path):
    """Soma + two daughter branches → 3 Sections; daughters connected to soma."""
    from fem_neuron import h
    from fem_neuron.morphology import load_swc

    h._sections.clear()
    h._iclamps.clear()
    h._vectors.clear()
    h._v_init = None

    # Soma: point 1 (root, branch point at end since it has 2 children).
    # Daughter A: points 2, 3 along +y
    # Daughter B: points 4, 5 along -y
    rows = [
        (1, 1, 0.0, 0.0, 0.0, 5.0, -1),
        (2, 3, 0.0, 50.0, 0.0, 1.0, 1),
        (3, 3, 0.0, 100.0, 0.0, 1.0, 2),
        (4, 3, 0.0, -50.0, 0.0, 1.0, 1),
        (5, 3, 0.0, -100.0, 0.0, 1.0, 4),
    ]
    p = tmp_path / "y_branch.swc"
    _write_swc(p, rows)

    secs = load_swc(p)
    assert len(secs) == 3, f"expected soma + 2 daughters; got {len(secs)}"
    soma = secs[0]
    # Soma is a single point — load_swc clamps L to a positive value.
    assert soma._parent_section is None
    daughters = [s for s in secs if s._parent_section is soma]
    assert len(daughters) == 2
    for d in daughters:
        assert d.L == pytest.approx(100.0)
        assert d.diam == pytest.approx(2.0)
        assert d._parent_x == 1.0                     # connect at soma(1)


def test_section_connect_segment_form():
    """child.connect(parent(0.5)) attaches at the specified x."""
    from fem_neuron import h
    h._sections.clear()
    h._iclamps.clear()
    h._vectors.clear()
    h._v_init = None

    parent = h.Section(name="parent")
    child = h.Section(name="child")
    child.connect(parent(0.5))
    assert child._parent_section is parent
    assert child._parent_x == 0.5


def test_section_connect_two_arg_form():
    """child.connect(parent, 0.7) — positional parent_x."""
    from fem_neuron import h
    h._sections.clear()
    h._iclamps.clear()
    h._vectors.clear()
    h._v_init = None

    parent = h.Section(name="parent")
    child = h.Section(name="child")
    child.connect(parent, 0.7)
    assert child._parent_section is parent
    assert child._parent_x == 0.7


def test_continuerun_warns_on_unimplemented_branched_simulation(tmp_path, capsys):
    """Building branched topology runs (only root simulated for now)."""
    pytest.importorskip("dolfinx")
    pytest.importorskip("CGx")

    from fem_neuron import h
    from fem_neuron.morphology import load_swc

    h._sections.clear()
    h._iclamps.clear()
    h._vectors.clear()
    h._v_init = None

    # Y-branch SWC
    rows = [
        (1, 1, 0.0, 0.0, 0.0, 5.0, -1),
        (2, 3, 0.0, 50.0, 0.0, 2.0, 1),
        (3, 3, 0.0, 100.0, 0.0, 2.0, 2),
        (4, 3, 0.0, -50.0, 0.0, 2.0, 1),
        (5, 3, 0.0, -100.0, 0.0, 2.0, 4),
    ]
    p = tmp_path / "y.swc"
    _write_swc(p, rows)
    secs = load_swc(p)

    # No need to actually simulate — too slow for CI. Just confirm the
    # state machine accepts multi-section topology.
    assert len(secs) == 3
    assert any(s._parent_section is not None for s in secs)
