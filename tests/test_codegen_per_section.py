"""Per-section dispatch of codegen mechanisms.

Under per-section dispatch the shim creates one IonicModel instance per
(section, mechanism), all sharing the problem-level state Functions.
Each membrane DOF must be advanced by exactly one instance per step —
before this was enforced, an 87-section cell advanced every gate ~87×
per step, which made Na inactivation instantaneous and suppressed APs.
"""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest

dfx = pytest.importorskip("dolfinx")
pytest.importorskip("CGx")

from mpi4py import MPI

from fem_neuron._codegen import extract_spec, parse_mod, write_python
from fem_neuron._codegen.runtime import owned_dofs

TAG_A, TAG_B = 100, 101

MOD_SRC = """
NEURON {
    SUFFIX tst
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
    gna = tadj * gbar * m^3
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
"""


def _fake_problem():
    """Unit cube whose z=0 face is split into two membrane tags that
    share the vertices along x=0.5 (a section junction)."""
    mesh = dfx.mesh.create_unit_cube(MPI.COMM_WORLD, 4, 4, 4, dfx.mesh.CellType.tetrahedron)
    fdim = mesh.topology.dim - 1
    facets = dfx.mesh.locate_entities_boundary(mesh, fdim, lambda x: np.isclose(x[2], 0.0))
    mid = dfx.mesh.compute_midpoints(mesh, fdim, facets)
    values = np.where(mid[:, 0] < 0.5, TAG_A, TAG_B).astype(np.int32)
    order = np.argsort(facets)
    boundaries = dfx.mesh.meshtags(mesh, fdim, facets[order], values[order])
    V = dfx.fem.functionspace(mesh, ("Lagrange", 1))
    p = SimpleNamespace(
        mesh=mesh, V=V, boundaries=boundaries, gamma_tags=(TAG_A, TAG_B),
        phi_m_prev=dfx.fem.Function(V),
        phi_m_init=dfx.fem.Constant(mesh, -0.065),
        dt=dfx.fem.Constant(mesh, 25e-6),
    )
    p.phi_m_prev.x.array[:] = -0.065
    return p


def _membrane_dofs(p, tags):
    fdim = p.mesh.topology.dim - 1
    facets = p.boundaries.indices[np.isin(p.boundaries.values, tags)]
    return set(dfx.fem.locate_dofs_topological(p.V, fdim, facets).tolist())


def _load_generated(tmp_path):
    mod = tmp_path / "tst.mod"
    mod.write_text(MOD_SRC)
    out = write_python(extract_spec(parse_mod(mod)), mod, tmp_path / "tst_gen.py")
    spec = importlib.util.spec_from_file_location("tst_gen", out)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, out.read_text()


def test_owned_dofs_partitions_shared_junction():
    p = _fake_problem()
    a = owned_dofs(SimpleNamespace(problem=p, tags=(TAG_A,)), "x")
    b = owned_dofs(SimpleNamespace(problem=p, tags=(TAG_B,)), "x")
    assert not set(a.tolist()) & set(b.tolist())
    assert set(a.tolist()) | set(b.tolist()) == _membrane_dofs(p, [TAG_A, TAG_B])
    # The seam DOFs exist and went to the first claimant.
    assert _membrane_dofs(p, [TAG_A]) & _membrane_dofs(p, [TAG_B])
    assert set(a.tolist()) == _membrane_dofs(p, [TAG_A])


def test_owned_dofs_single_instance_covering_all_tags_is_none():
    p = _fake_problem()
    assert owned_dofs(SimpleNamespace(problem=p, tags=(TAG_A, TAG_B)), "y") is None


def test_generated_conductance_includes_tadj_and_powers(tmp_path):
    _, src = _load_generated(tmp_path)
    assert "self._gfac_tadj*self._gbar_si*p._tst_m**3" in src


def test_two_instances_advance_each_gate_once(tmp_path):
    module, _ = _load_generated(tmp_path)
    p = _fake_problem()
    cls = module.TstGenerated
    models = [cls(p, tags=(TAG_A,), celsius=37.0), cls(p, tags=(TAG_B,), celsius=37.0)]
    for m in models:
        m._init()
    m0 = 1.0 / (1 + np.exp(35.0 / 9))  # minf(-65 mV)
    np.testing.assert_allclose(models[0]._gfac_tadj.value, 2.3 ** 1.4)

    p.phi_m_prev.x.array[:] = -0.030  # minf(-30 mV) = 0.5
    for m in models:
        m.update_gating_variables()

    expected = 0.5 - (0.5 - m0) * np.exp(-0.025 / 1.0)  # one dt=0.025 ms step
    dofs = sorted(_membrane_dofs(p, [TAG_A, TAG_B]))
    np.testing.assert_allclose(p._tst_m.x.array[dofs], expected, rtol=1e-12)
    # ina is stored per DOF for downstream mechanisms (full-length array).
    assert p._ina.shape == p.phi_m_prev.x.array.shape

    # The implicit-g LHS reads a snapshot that only moves on sync.
    np.testing.assert_allclose(p._tst_m_lhs.x.array[dofs], m0, rtol=1e-12)
    for m in models:
        m.sync_lhs_state()
    np.testing.assert_allclose(p._tst_m_lhs.x.array[dofs], expected, rtol=1e-12)
