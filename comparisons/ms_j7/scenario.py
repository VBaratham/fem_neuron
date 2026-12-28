"""Mainen & Sejnowski 1996 layer-4 spiny stellate (cell j7), fig1b protocol.

Cells live in ``./cells/`` next to this file. They aren't redistributed in
the repo — run ``python comparisons/ms_j7/setup.py`` once to fetch from
ModelDB 2488 and compile the NMODL mechanisms.

Paper protocol: 0.07 nA at the soma from t=5 ms, at the model's 37 °C
(set in ``demofig1.hoc``). NEURON fires its first AP at t≈29 ms;
``tstop=40`` captures it plus the AHP onset.

``comparisons/ms_j7_diag/`` reuses ``run_protocol`` with a 1 nA step,
which fires within ~1.5 ms and is ~8× cheaper to run.

Run via ``python comparisons/runner.py ms_j7``.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from fem_neuron.recording import record_v_e

CELLS_DIR = (Path(__file__).parent / "cells").resolve()

# 12 log-spaced radial probes from 20 µm (just outside the soma) to
# 250 µm in the cell's HOC frame, all at z=0, well inside the 1000 µm pad.
PROBES_UM = tuple((float(r), 0.0, 0.0) for r in np.geomspace(20.0, 250.0, 12))

# The runner cd's here BEFORE importing neuron so NEURON's HOC path
# resolution (which latches the cwd at import time) finds demofig1.hoc.
WORKING_DIR = CELLS_DIR

FEM_CONFIG = {
    # Reuse the LHS (and its MUMPS factorization) while the membrane is
    # quiet; reassemble whenever V_m moves > 1 mV. On the 1 nA diagnostic
    # this matched per-step reassembly to 0.18 mV with 114/200 assemblies.
    "solver": {
        "direct_solver": True,
        "reassemble_lhs_every": 1000,
        "reassemble_lhs_dv_mV": 1.0,
    },
    # σ=0.53 matches NEURON's Ra=150 Ω·cm cable gradient on the
    # two-section pas-only calibration.
    # The mesh counts the soma's end caps; NEURON doesn't.
    "bio": {
        "axial_conductivity_scale": 0.53,
        "match_membrane_area": os.environ.get("FEM_MATCH_AREA", "soma"),
    },
    "mesh": {
        # cylinder_cone hits "Impossible to mesh periodic surface" on j7;
        # polygonal prisms + endpoint-simplified polylines keep gmsh happy.
        "primitive_shape": "polygonal_prism",
        "simplify_pt3d_polyline": True,
        "refined_section_diam_threshold_um": 0.0,
        "ecs_pad_um": 1000.0,
        "h_outer_um": 200.0,
        "grade_distance_um": 300.0,
        "h_membrane_um": 1.5,
    },
}

META = {
    "title": "M&S 1996 j7 — fig1b (0.07 nA at soma)",
    "site": "iseg(0.5)",
    "stim_t_ms": 5.0,
    "stim_amp_nA": 0.07,
    "stim_dur_ms": 900.0,
    "v_e_t_radii_um": (70.0, 100.0),
    "fem_config": FEM_CONFIG,
}


def run_protocol(h, *, amp_nA: float | None, delay_ms: float | None, tstop_ms: float,
                 dt_ms: float = 0.025) -> dict:
    """Load j7 via demofig1.hoc's fig1b(), optionally override the soma
    IClamp, run, and return V_m at iseg/hill/soma plus V_e at PROBES_UM.

    ``amp_nA`` / ``delay_ms`` of None keep fig1b's values (0.07 nA, 5 ms).
    """
    if not (CELLS_DIR / "demofig1.hoc").is_file():
        raise RuntimeError(
            f"M&S 1996 archive not found at {CELLS_DIR}. "
            f"Run `python comparisons/ms_j7/setup.py` first."
        )

    # Wrapper triggers fig1b() at HOC parse time so both NEURON (live
    # interpreter) and fem_neuron (subprocess parser) see the same
    # cell-construction path.
    lines = ['load_file("nrngui.hoc")', 'load_file("demofig1.hoc")', "fig1b()"]
    if amp_nA is not None:
        lines.append(f"st.amp = {amp_nA}")
    if delay_ms is not None:
        lines.append(f"st.del = {delay_ms}")
    # The axon has no traced points. define_shape() (which the shim calls
    # too) places it; without it NEURON's line-source V_e put every axon
    # section at the origin. It starts the hillock at the soma center, so
    # a 3D mesh buries all 10 µm of it.
    # So slide the whole axon out along its axis (+y) to the soma surface,
    # for both backends. FEM_AXON_SHIFT_UM=0 turns this off.
    shift = float(os.environ.get("FEM_AXON_SHIFT_UM", "11.3"))
    lines.append("define_shape()")
    if shift:
        lines += [
            "fem_neuron_keep_shape = 1",
            "proc shift_axon() { local i",
            "  for i = 0, n3d()-1 pt3dchange(i, x3d(i), y3d(i)+$1, z3d(i), diam3d(i))",
            "}",
            *(f'forsec "{n}" shift_axon({shift})' for n in ("hill", "iseg", "myelin", "node")),
        ]
    # Per-shift name: runs with different geometry may overlap in time.
    wrapper = CELLS_DIR / f"_msj7_comparison_wrapper_{shift:g}.hoc"
    wrapper.write_text("\n".join(lines) + "\n")
    try:
        # Basename, not absolute path: demofig1.hoc's xopen("cells/j7.hoc")
        # only resolves with cwd = CELLS_DIR, which the runner sets.
        h.load_file(wrapper.name)
    finally:
        wrapper.unlink(missing_ok=True)

    secs = {s.name(): s for s in h.allsec()}
    try:
        soma, iseg, hill = secs["soma"], secs["iseg"], secs["hill"]
    except KeyError as e:
        raise RuntimeError(f"missing section {e} after loading fig1b()") from None

    # Recording order [iseg, soma, hill] is what diag_compare.py assumes.
    v_vec = h.Vector().record(iseg(0.5)._ref_v)
    v_soma = h.Vector().record(soma(0.5)._ref_v)
    v_hill = h.Vector().record(hill(0.5)._ref_v)
    t_vec = h.Vector().record(h._ref_t)
    v_e_rec = record_v_e(h, PROBES_UM)

    # NEURON-only channel state (fem_neuron has no _ref_<var> API; the
    # FEM side reports codegen state via h._last_mech_state_xt instead).
    nrn_state = {}
    seg, soma_seg = iseg(0.5), soma(0.5)
    if hasattr(seg, "_ref_m_na"):
        nrn_state["m_na_iseg"] = h.Vector().record(seg._ref_m_na)
        nrn_state["h_na_iseg"] = h.Vector().record(seg._ref_h_na)
        nrn_state["ina_iseg"] = h.Vector().record(seg._ref_ina)
    if hasattr(seg, "_ref_n_kv"):
        nrn_state["n_kv_iseg"] = h.Vector().record(seg._ref_n_kv)
        nrn_state["ik_iseg"] = h.Vector().record(seg._ref_ik)
    if hasattr(soma_seg, "_ref_cai"):
        nrn_state["cai_soma"] = h.Vector().record(soma_seg._ref_cai)
    if hasattr(soma_seg, "_ref_ica"):
        nrn_state["ica_soma"] = h.Vector().record(soma_seg._ref_ica)
    if hasattr(soma_seg, "_ref_ina"):
        nrn_state["ina_soma"] = h.Vector().record(soma_seg._ref_ina)

    h.tstop = tstop_ms
    h.dt = dt_ms
    # demofig1.hoc sets celsius=37; don't override. Pass v_init (-70)
    # explicitly: plain finitialize() would start NEURON at -65 mV while
    # fem_neuron parses v_init=-70 from the HOC.
    h.finitialize(h.v_init)
    h.continuerun(h.tstop)

    out = {
        "t_ms": np.asarray(t_vec.to_python()),
        "v_mV": np.asarray(v_vec.to_python()),
        "v_e_uV": v_e_rec.read(),
        "probes_um": np.asarray(PROBES_UM),
        "v_soma_mV": np.asarray(v_soma.to_python()),
        "v_hill_mV": np.asarray(v_hill.to_python()),
    }
    v_seg = v_e_rec.read_v_m_mV()
    if v_seg is not None:
        out["v_seg_mV"] = np.asarray(v_seg)
        out["seg_endpoints_um"] = np.asarray(v_e_rec.seg_endpoints_um)
    for name, vec in nrn_state.items():
        arr = np.asarray(vec.to_python())
        if arr.size > 0:
            out[name] = arr
    fem_mech = getattr(h, "_last_mech_state_xt", None)
    if fem_mech:
        for k, v in fem_mech.items():
            out[f"fem{k}_xt"] = np.asarray(v)  # (n_samples, n_t+1)
        out["fem_sample_labels"] = np.array(["iseg", "soma", "hill"])
    fem_c_i = getattr(h, "_last_c_i_xt", None)
    if fem_c_i is not None:
        out["fem_c_i_xt"] = np.asarray(fem_c_i)  # (n_ions, n_samples, n_t+1)
        ion_names = getattr(h, "_last_ion_names", None)
        if ion_names is not None:
            out["fem_ion_names"] = np.array(list(ion_names))
    return out


def run(h) -> dict:
    return run_protocol(h, amp_nA=None, delay_ms=None, tstop_ms=40.0)
