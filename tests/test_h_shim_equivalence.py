"""M2 acceptance: the `h` shim should produce the same V_m as the direct
cylinder_compare runner for the same passive scenario.

Demonstrates that a NEURON-style script (`from fem_neuron import h; ...`)
produces a result equivalent to driving cgx through the lower-level API.
"""

from __future__ import annotations

import pytest


@pytest.mark.slow
def test_h_shim_produces_same_result_as_direct_runner(tmp_path):
    """Write the same passive cylinder simulation two ways and compare V_m at the center."""
    pytest.importorskip("dolfinx")
    pytest.importorskip("CGx")

    # Same parameters for both paths
    L_um = 200.0
    diam_um = 10.0
    Ra = 100.0
    Rm = 10_000.0
    Cm = 1.0
    e_pas_mV = -70.0
    v_init_mV = -65.0
    dt_ms = 1.0
    t_stop_ms = 30.0

    # ---- Path A: drive run_fem directly via CylinderScenario ----
    from pathlib import Path
    from fem_neuron._validation import CylinderScenario, run_fem
    sc = CylinderScenario(
        L_um=L_um, diam_um=diam_um,
        Ra_ohm_cm=Ra, Rm_ohm_cm2=Rm, Cm_uF_cm2=Cm,
        e_leak_mV=e_pas_mV, v_init_mV=v_init_mV,
        t_stop_ms=t_stop_ms, dt_ms=dt_ms,
        sample_x_norm=(0.5,),
        I_inj_nA=0.0,                  # relaxation only — quickest path
        n_lateral=10,
        direct_solver=False,           # iterative, faster
        # Same mesh sizing the shim picks for a single section (see
        # `_h.continuerun`): the config-default 200 µm pad leaves no
        # cells inside a 5 µm-radius cylinder at n_lateral=10.
        ecs_pad_um=max(10.0, 2.0 * diam_um),
        n_axial_override=20,
    )
    direct_result = run_fem(sc, work_dir=tmp_path / "direct")
    v_m_direct_final_mV = float(direct_result.V_m_xt_V[0, -1] * 1e3)

    # ---- Path B: drive through `from fem_neuron import h` ----
    # NEURON conversion: pas.g [S/cm²] = 1/Rm[Ω·cm²]
    g_pas = 1.0 / Rm

    # We re-import h fresh each test (it's a singleton; clear collected state by
    # mutating private members directly).
    from fem_neuron import h
    h._sections = []
    h._iclamps = []
    h._vectors = []
    h._v_init = None

    sec = h.Section(name="cyl")
    sec.L = L_um
    sec.diam = diam_um
    sec.Ra = Ra
    sec.cm = Cm
    sec.insert("pas")
    for seg in sec:
        seg.pas.g = g_pas
        seg.pas.e = e_pas_mV
    v_vec = h.Vector().record(sec(0.5)._ref_v)

    h.dt = dt_ms
    h.finitialize(v_init_mV)
    h.continuerun(t_stop_ms)
    v_m_shim_final_mV = float(v_vec.to_python()[-1])

    # ---- Compare ----
    diff = abs(v_m_direct_final_mV - v_m_shim_final_mV)
    print(f"\n[h-shim equivalence] direct={v_m_direct_final_mV:.4f} mV, "
          f"shim={v_m_shim_final_mV:.4f} mV, diff={diff:.4f} mV")
    # Should agree exactly modulo floating-point — both paths invoke the same
    # underlying run_fem with the same scenario (the shim builds it from h state).
    assert diff < 0.01, (
        f"h-shim and direct API disagree on V_m: "
        f"direct={v_m_direct_final_mV} mV, shim={v_m_shim_final_mV} mV"
    )
