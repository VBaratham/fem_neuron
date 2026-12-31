"""Mainen & Sejnowski 1996 layer-4 spiny stellate (cell j7), fig1b protocol.

Cells live in ``./cells/`` next to this file. They aren't redistributed in
the repo — run ``python comparisons/ms_j7/setup.py`` once to fetch from
ModelDB 2488 and compile the NMODL mechanisms.

Paper protocol: 0.07 nA at the soma from t=5 ms, at the model's 37 °C
(set in ``demofig1.hoc``). NEURON fires its first AP at t≈39 ms;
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
# 250 µm in the cell's HOC frame, all at z=0, well inside the 4000 µm pad.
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
    # 100/Ra. Straightened sections keep their axial resistance and get
    # NEURON's membrane area.
    "bio": {
        "axial_conductivity_scale": 0.667,
        # The HOC's ena=60, ek=-90, as NEURON uses them.
        "reversal_source": "nmodl_assigned",
        "match_membrane_area": os.environ.get("FEM_MATCH_AREA", "all"),
        "match_axial_profile": True, "match_membrane_profile": True,
    },
    "mesh": {
        # cylinder_cone hits "Impossible to mesh periodic surface" on j7;
        # polygonal prisms + endpoint-simplified polylines keep gmsh happy.
        "primitive_shape": "polygonal_prism",
        "simplify_pt3d_polyline": True,
        "refined_section_diam_threshold_um": 0.0,
        # Walls at 0 V: a 4 mm margin keeps their pull on V_e to 1-8%.
        # Elements grow 0.67 µm per µm from the membrane; with a known
        # current the mesh gives V_e 6-15% low.
        "ecs_pad_um": 4000.0,
        "h_outer_um": 800.0,
        "grade_distance_um": 1200.0,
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


# Where each dendrite's trunk starts, relative to the soma's end center
# (0, 0, 10.4946). define_shape() slides all six trunks to that one point;
# these undo that (FEM_DENDRITES=shape keeps define_shape()'s layout). The file doesn't say where the
# soma sat, so its position is the one that needs the smallest nudges to
# start every trunk 0.4 µm inside it: under 1.2 µm, except a5 (2.7 µm).
_TRACED_TRUNK_SHIFT_UM = {
    "a1_": (-4.792, 0.417, -10.095),
    "a2_": (10.099, 4.370, -10.095),
    "a3_": (0.458, -3.833, -10.095),
    "a4_": (-0.792, 6.917, -10.095),
    "a5_": (4.208, 6.667, -0.400),
    "a6_": (-1.782, 10.859, -6.206),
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
    # then turn it about the soma's axis (z): straight along +y it touches a
    # dendrite 43 µm out, and the mesher fuses the two. Same for both
    # backends. FEM_AXON_SHIFT_UM=0 / FEM_AXON_ANGLE_DEG=0 turn these off.
    shift = float(os.environ.get("FEM_AXON_SHIFT_UM", "11.3"))
    angle = float(os.environ.get("FEM_AXON_ANGLE_DEG", "70"))
    lines.append("define_shape()")
    if shift or angle:
        c, s_ = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        lines += [
            "fem_neuron_keep_shape = 1",
            "proc move_axon() { local i, x, y",
            "  for i = 0, n3d()-1 {",
            f"    x = x3d(i)  y = y3d(i) + {shift}",
            f"    pt3dchange(i, x*({c:.9f}) - y*({s_:.9f}), "
            f"x*({s_:.9f}) + y*({c:.9f}), z3d(i), diam3d(i))",
            "  }",
            "}",
            *(f'forsec "{n}" move_axon()' for n in ("hill", "iseg", "myelin", "node")),
        ]
    # Dendrites: "traced" (default) moves each tree rigidly back to where it
    # was traced, "shape" keeps define_shape()'s layout. NEURON's V_m is the
    # same.
    dendrites = os.environ.get("FEM_DENDRITES", "traced")
    if dendrites == "traced":
        lines += [
            "fem_neuron_keep_shape = 1",
            "proc move_tree() { local i",
            "  for i = 0, n3d()-1 {",
            "    pt3dchange(i, x3d(i)+$1, y3d(i)+$2, z3d(i)+$3, diam3d(i))",
            "  }",
            "}",
            *(f'forsec "{n}" move_tree({x}, {y}, {z})'
              for n, (x, y, z) in _TRACED_TRUNK_SHIFT_UM.items()),
        ]
    elif dendrites != "shape":
        raise ValueError(f"FEM_DENDRITES must be 'shape' or 'traced', got {dendrites!r}")
    # Per-geometry name: runs with different geometry may overlap in time.
    wrapper = CELLS_DIR / f"_msj7_comparison_wrapper_{shift:g}_{angle:g}_{dendrites}.hoc"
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
    # Every section's midpoint plus both ends of the soma, for V_m maps.
    site_segs = [soma(0.01), soma(0.99)] + [s(0.5) for s in h.allsec()]
    site_names = ["soma(0.01)", "soma(0.99)"] + [s.name() for s in h.allsec()]
    site_vecs = [h.Vector().record(g._ref_v) for g in site_segs]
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
        "v_sites_mV": np.array([v.to_python() for v in site_vecs]),
        "site_names": np.array(site_names),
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
        out["fem_sample_labels"] = np.array(["iseg", "soma", "hill", *site_names])
    fem_c_i = getattr(h, "_last_c_i_xt", None)
    if fem_c_i is not None:
        out["fem_c_i_xt"] = np.asarray(fem_c_i)  # (n_ions, n_samples, n_t+1)
        ion_names = getattr(h, "_last_ion_names", None)
        if ion_names is not None:
            out["fem_ion_names"] = np.array(list(ion_names))
    return out


def run(h) -> dict:
    return run_protocol(h, amp_nA=None, delay_ms=None, tstop_ms=40.0)
