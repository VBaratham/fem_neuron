"""M4 V_m discrepancy diagnostic: factor out which variable causes the
~22 mV FEM-vs-NEURON V_m offset that appeared in `m4_y_junction_compare`.

Three setups, all single-section (no Y), driven through the branched
mesher so the only difference vs the M4 Y-junction script is the
absence of branches:

  A) "M1-like":  L=1000 µm, d=10 µm  — close to the M1 setup that gave
     ≈0.3 mV agreement with NEURON. If FEM matches NEURON here, the
     branched mesher itself is fine.
  B) "thin short": L=200 µm, d=4 µm  — same shape as one M4 daughter,
     but no Y. If FEM matches NEURON here, the Y-junction is to blame.
  C) "thin long":  L=1000 µm, d=4 µm — isolates diameter effect from
     length effect.

Each run reports V_m at sec(0) (injection end), sec(0.5), sec(1.0)
versus NEURON's analytical/numerical answer.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np


def run_neuron_single(L_um: float, diam_um: float,
                      t_stop_ms: float, dt_ms: float,
                      I_inj_nA: float):
    from neuron import h
    h.load_file("stdrun.hoc")

    sec = h.Section(name="cable")
    sec.L = L_um; sec.diam = diam_um
    sec.Ra = 100; sec.cm = 1
    sec.nseg = max(21, int(L_um // 10))
    sec.insert("pas")
    for seg in sec:
        seg.pas.g = 1e-4
        seg.pas.e = -70.0

    h.pt3dclear(sec=sec)
    h.pt3dadd(0.0, 0.0, 0.0, diam_um, sec=sec)
    h.pt3dadd(0.0, 0.0, L_um, diam_um, sec=sec)

    iclamp = h.IClamp(sec(0.0))
    iclamp.delay = 0.0; iclamp.dur = t_stop_ms; iclamp.amp = I_inj_nA

    v0 = h.Vector().record(sec(0.0)._ref_v)
    v_mid = h.Vector().record(sec(0.5)._ref_v)
    v1 = h.Vector().record(sec(1.0)._ref_v)
    t = h.Vector().record(h._ref_t)

    h.dt = dt_ms
    h.finitialize(-70.0)
    h.continuerun(t_stop_ms)
    return {
        "t_ms": np.asarray(t.to_python()),
        "v0":   np.asarray(v0.to_python()),
        "v_mid":np.asarray(v_mid.to_python()),
        "v1":   np.asarray(v1.to_python()),
    }


def run_fem_single(L_um: float, diam_um: float,
                   t_stop_ms: float, dt_ms: float,
                   I_inj_nA: float,
                   ecs_pad_um: float, h_membrane_um: float,
                   h_outer_um: float, grade_distance_um: float,
                   optimize_netgen: bool = False,
                   v_e_probes_um: tuple = ()):
    from fem_neuron.mesh.branched import SectionPath
    from fem_neuron._validation.branched_compare import (
        BranchedScenario, run_fem_branched,
    )

    sec_path = SectionPath(
        points_um=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, L_um]]),
        diameter_um=diam_um,
    )
    r = diam_um / 2.0
    samples = (
        (0.0, r, 0.0),
        (0.0, r, L_um / 2.0),
        (0.0, r, L_um),
    )
    scen = BranchedScenario(
        sections=[sec_path],
        Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
        e_leak_mV=-70.0, v_init_mV=-70.0,
        t_stop_ms=t_stop_ms, dt_ms=dt_ms,
        mechanism="passive",
        I_inj_nA=I_inj_nA,
        inj_position_um=(0.0, 0.0, 0.0),
        inj_radius_um=10.0,
        ecs_pad_um=ecs_pad_um,
        graded_h_membrane_um=h_membrane_um,
        graded_h_outer_um=h_outer_um,
        graded_grade_distance_um=grade_distance_um,
        sample_positions_um=samples,
        probe_positions_um=tuple(v_e_probes_um),
        outer_wall_bc="dirichlet",
        dirichlet_concentrations_at_wall=False,
        optimize_netgen=optimize_netgen,
    )
    with tempfile.TemporaryDirectory(prefix="fem_diag_") as tmp:
        res = run_fem_branched(scen, work_dir=Path(tmp))
    out = {
        "t_ms": res.t_s * 1e3,
        "v0":   res.V_m_xt_V[0] * 1e3,
        "v_mid":res.V_m_xt_V[1] * 1e3,
        "v1":   res.V_m_xt_V[2] * 1e3,
    }
    if v_e_probes_um:
        out["v_e_probe_xt_V"] = res.extra["V_e_probe_xt_V"]
    return out


def run_case(label: str, L_um: float, diam_um: float,
             ecs_pad_um: float, h_membrane_um: float,
             h_outer_um: float, grade_distance_um: float,
             optimize_netgen: bool = False,
             v_e_probes_um: tuple = ()):
    import sys, traceback
    print(f"\n=== {label}: L={L_um}µm, d={diam_um}µm "
          f"(optimize_netgen={optimize_netgen}) ===", flush=True)
    try:
        neu = run_neuron_single(L_um, diam_um, 50.0, 0.5, 0.5)
        fem = run_fem_single(
            L_um, diam_um, 50.0, 0.5, 0.5,
            ecs_pad_um=ecs_pad_um,
            h_membrane_um=h_membrane_um,
            h_outer_um=h_outer_um,
            grade_distance_um=grade_distance_um,
            optimize_netgen=optimize_netgen,
            v_e_probes_um=v_e_probes_um,
        )
    except Exception as e:
        print(f"  *** CASE FAILED: {e!r}", flush=True)
        traceback.print_exc()
        return None
    final = -1
    print(f"  NEU V_m at t={neu['t_ms'][final]:.1f} ms: "
          f"sec(0)={neu['v0'][final]:.3f}  "
          f"sec(0.5)={neu['v_mid'][final]:.3f}  "
          f"sec(1)={neu['v1'][final]:.3f}  mV", flush=True)
    print(f"  FEM V_m at t={fem['t_ms'][final]:.1f} ms: "
          f"sec(0)={fem['v0'][final]:.3f}  "
          f"sec(0.5)={fem['v_mid'][final]:.3f}  "
          f"sec(1)={fem['v1'][final]:.3f}  mV", flush=True)
    print(f"  Δ (NEU - FEM):           "
          f"sec(0)={neu['v0'][final]-fem['v0'][final]:+7.3f}  "
          f"sec(0.5)={neu['v_mid'][final]-fem['v_mid'][final]:+7.3f}  "
          f"sec(1)={neu['v1'][final]-fem['v1'][final]:+7.3f}  mV", flush=True)
    if v_e_probes_um and "v_e_probe_xt_V" in fem:
        v_e_arr = fem["v_e_probe_xt_V"][:, final] * 1e6  # µV
        # Match probes to LSA on NEURON i_mem at the same r at t_final
        try:
            from fem_neuron._validation import (
                cgx_sigma_e_S_per_m, line_source_potential,
                record_neuron_segment_imem, finalize_neuron_recording,
            )
            # We need NEURON's i_mem; rerun NEURON with imem recording.
            from neuron import h
            h.load_file("stdrun.hoc")
            sec = h.Section(name="cab2")
            sec.L = L_um; sec.diam = diam_um
            sec.Ra = 100; sec.cm = 1
            sec.nseg = max(21, int(L_um // 10))
            sec.insert("pas")
            for s in sec:
                s.pas.g = 1e-4; s.pas.e = -70.0
            h.pt3dclear(sec=sec)
            h.pt3dadd(0.0, 0.0, 0.0, diam_um, sec=sec)
            h.pt3dadd(0.0, 0.0, L_um, diam_um, sec=sec)
            ic = h.IClamp(sec(0.0))
            ic.delay = 0.0; ic.dur = 50.0; ic.amp = 0.5
            t_vec = h.Vector().record(h._ref_t)
            imem_rec, imem_h = record_neuron_segment_imem([sec])
            h.dt = 0.5
            h.finitialize(-70.0)
            h.continuerun(50.0)
            imem = finalize_neuron_recording(imem_rec, imem_h, t_vec)
            probes_arr = np.asarray(v_e_probes_um)
            V_e_lsa = line_source_potential(
                probes_arr, imem.p1_um, imem.p2_um, imem.imem_st,
                sigma_S_per_m=cgx_sigma_e_S_per_m(), r_min_um=1.0,
            ) * 1e6
            lsa_final = V_e_lsa[:, -1]
            print("  V_e at t_final, FEM (direct) vs LSA(NEU i_mem):",
                  flush=True)
            for p, fv, lv in zip(probes_arr, v_e_arr, lsa_final):
                ratio = fv / lv if lv != 0 else float("nan")
                print(f"    r={p[1]:6.1f} µm: FEM {fv:8.3f} µV  "
                      f"LSA {lv:8.3f} µV  ratio {ratio:5.2f}", flush=True)
        except Exception as exc:
            print(f"  (V_e LSA comparison failed: {exc})", flush=True)
    return neu, fem


_V_E_PROBES = (
    (0.0, 8.0, 500.0),
    (0.0, 13.0, 500.0),
    (0.0, 25.0, 500.0),
    (0.0, 50.0, 500.0),
    (0.0, 100.0, 500.0),
    (0.0, 300.0, 500.0),
    (0.0, 600.0, 500.0),
    (0.0, 900.0, 500.0),
)
CASES = {
    "A": dict(L_um=1000.0, diam_um=10.0, ecs_pad_um=200.0,
              h_membrane_um=2.5, h_outer_um=80.0, grade_distance_um=200.0,
              label="A: M1-like (long fat, M1-like dims)"),
    "B": dict(L_um=200.0, diam_um=4.0, ecs_pad_um=100.0,
              h_membrane_um=2.5, h_outer_um=40.0, grade_distance_um=60.0,
              label="B: M4-like (short thin, no Y)"),
    "C": dict(L_um=1000.0, diam_um=4.0, ecs_pad_um=200.0,
              h_membrane_um=2.5, h_outer_um=80.0, grade_distance_um=200.0,
              label="C: long thin"),
    "D": dict(L_um=1000.0, diam_um=10.0, ecs_pad_um=1000.0,
              h_membrane_um=1.5, h_outer_um=100.0, grade_distance_um=300.0,
              v_e_probes_um=_V_E_PROBES,
              label="D: M1-like, M3.5 mesh params (pad=1000, h_m=1.5)"),
    "D_netgen": dict(L_um=1000.0, diam_um=10.0, ecs_pad_um=1000.0,
                     h_membrane_um=1.5, h_outer_um=100.0, grade_distance_um=300.0,
                     optimize_netgen=True,
                     v_e_probes_um=_V_E_PROBES,
                     label="D_netgen: case D + gmsh.OptimizeMesh('Netgen')"),
    "D_fine": dict(L_um=1000.0, diam_um=10.0, ecs_pad_um=1000.0,
                   h_membrane_um=1.0, h_outer_um=100.0, grade_distance_um=300.0,
                   v_e_probes_um=_V_E_PROBES,
                   label="D_fine: case D with finer h_membrane=1.0"),
    "E": dict(L_um=200.0, diam_um=4.0, ecs_pad_um=300.0,
              h_membrane_um=1.0, h_outer_um=40.0, grade_distance_um=80.0,
              label="E: M4-like with finer mesh + bigger pad"),
}


if __name__ == "__main__":
    import sys
    case_keys = sys.argv[1:] if len(sys.argv) > 1 else list(CASES.keys())
    for k in case_keys:
        if k not in CASES:
            print(f"Unknown case {k!r}; available: {list(CASES)}")
            continue
        spec = dict(CASES[k])
        label = spec.pop("label")
        run_case(label, **spec)
