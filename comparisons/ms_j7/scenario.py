"""Mainen & Sejnowski 1996 layer-4 spiny stellate (cell j7), fig1b protocol.

Cells live in ``./cells/`` next to this file. They aren't redistributed in
the repo — run ``python comparisons/ms_j7/setup.py`` once to fetch from
ModelDB 2488 and compile the NMODL mechanisms.

Reproduces the M&S 1996 fig1b protocol exactly: 0.07 nA at the soma
from t=5 ms onward, with the model running at the paper's 37°C body
temperature (set in ``demofig1.hoc``; NEURON would fail to fire at
the HH default 6.3°C because the Na/K Q10 makes kinetics ~20× too
slow). NEURON sweep at celsius=37, amp=0.07 nA: first AP at t≈29 ms.
``tstop=40 ms`` keeps the FEM run wall time manageable while still
capturing the first AP + onset of AHP.

Run via ``python comparisons/runner.py ms_j7``.
"""
from __future__ import annotations
import json as _json
import os
from pathlib import Path
import numpy as np
from fem_neuron.recording import record_v_e

CELLS_DIR = (Path(__file__).parent / "cells").resolve()

# Tier-2 fit dispatch: when /tmp/ms_fit_params.json exists with
# ``_fast_mode``, drop h_membrane to 3 µm (~5× fewer tets, much faster
# per-evaluation). Read at module-load so META can be conditional.
_FIT_PATH = Path("/tmp/ms_fit_params.json")
_FIT_AT_LOAD = (
    _json.loads(_FIT_PATH.read_text()) if _FIT_PATH.is_file() else {}
)
_FAST_MODE = bool(_FIT_AT_LOAD.get("_fast_mode"))
_PICARD_AT_LOAD = int(_FIT_AT_LOAD.get("_picard_max_iters", 0))

# 12 log-spaced radial probes from 20 µm (just outside the soma) to
# 250 µm in the cell's HOC frame, all at z=0. j7's soma sits near
# (0,0,0) and the cell extends ~±200 µm in xy; r=250 sits at
# r/r_wall = 0.21 with our pad=1000 ECS box so all probes are inside
# the M1-validated clean zone. Outer probes that previously went to
# r=700 µm read ~0 µV regardless of pad (cell looks like a small
# multipole at that distance) and were dropped.
import numpy as _np
PROBES_UM = tuple(
    (float(r), 0.0, 0.0) for r in _np.geomspace(20.0, 250.0, 12)
)
del _np

# The runner cd's here BEFORE importing neuron so NEURON's HOC path
# resolution (which latches the cwd at import time) finds demofig1.hoc
# and friends.
WORKING_DIR = CELLS_DIR

META = {
    "title": "M&S j7 — DIAG3 active 1 nA × 5 ms (with fixed snap)",
    "site": "iseg(0.5)",
    "stim_t_ms": 1.0,
    "stim_amp_nA": 1.0,
    "stim_dur_ms": 5.0,
    # Pin V_e(t) to two probes that are both within the cell's xy
    # extent and both have strong-but-readable amplitudes. Putting
    # the inner probe at r=70 (peak ~1.4 µV) instead of r=30
    # (peak ~10 µV) makes the shared y-axis with r=100 (peak ~0.5 µV)
    # reasonable — 3× ratio rather than 20×. The runner picks the
    # closest ``probes_um`` entries to these radii.
    "v_e_t_radii_um": (70.0, 100.0),
    "fem_config": {
        # Established from prior j7 calibration (memory `m4_5_perf_plan`):
        # MUMPS direct + LHS reuse every 10 steps gives ~7× over per-step
        # assembly without changing V_m outcomes.
        "solver": {
            "direct_solver": True,
            "reassemble_lhs_every": 10,
            # Picard fixed-point coupling between PDE solve and gate
            # update. 0 = legacy operator splitting (dt-step ringing
            # on stiff HH). >=1 enables iteration; see SolverConfig.
            "picard_max_iters": _PICARD_AT_LOAD,
            # Partial-trace flush every N steps — useful for long
            # Picard runs. Output: comparisons/ms_j7/trace_fem_partial.npz.
            "partial_trace_every_steps": 10,
        },
        "bio": {
            # σ=0.53 was binary-searched on the 2-section pas-only test
            # to match NEURON's cable gradient within 0.4%. Closer to
            # 100% match here than the textbook-D σ=1.0 (60% match) or
            # the prior σ=0.65 (86%). M&S's multi-section loading may
            # want a slightly different σ but this is our best single
            # value.
            "axial_conductivity_scale": 0.53,
        },
        "mesh": {
            # Refinement test: thin sections (diam < 2 µm) get a finer
            # h_membrane to recover NEURON-cable-equivalent axial
            # impedance. Sweeping refined_h_membrane_um values to find
            # the minimum that closes the iseg-soma gradient gap.
            # Refinement test was a negative result — pas-only run
            # showed iseg-soma gradient unchanged at h=1.5 vs h=0.5.
            # Mesh resolution at the membrane isn't the bottleneck.
            # Disabled (threshold=0) to use uniform h_membrane.
            "refined_section_diam_threshold_um": 0.0,
            # cylinder_cone (default) hits "Impossible to mesh periodic
            # surface" on dense reconstructions like j7's 1500+ pt3d
            # points. polygonal_prism uses N-gon prisms (flat surfaces,
            # gmsh-robust; ~1% area error at N=12).
            "primitive_shape": "polygonal_prism",
            # j7 has ~1500 pt3d points across 81 sections; many short
            # segments inside long branches make the boolean fuse
            # over-fragment, which then breaks gmsh's HXT 3D mesher.
            # Simplify each section's polyline to its endpoints; loses
            # axial curvature detail but keeps the gmsh build tractable.
            "simplify_pt3d_polyline": True,
            # Pad=1000 µm puts the outer probe at r=250 at r/r_wall =
            # 0.21 (well inside M1's clean zone). Coarsen the bulk ECS
            # aggressively (h_outer=200, grade=300) so the bigger box
            # doesn't blow up to 1M+ tets — only the membrane skin
            # needs the fine 1.5 µm element size.
            "ecs_pad_um": 1000.0,
            "h_outer_um": 200.0,
            "grade_distance_um": 300.0,
            # h_membrane stays at 1.5 µm even during fitting — the
            # speedup at h=3 was only ~30% on M&S because h_outer=200
            # dominates the bulk volume. Better to fit at canonical
            # resolution so the result transfers without re-validation.
            "h_membrane_um": 1.5,
        },
    },
}


def run(h) -> dict:
    if not (CELLS_DIR / "demofig1.hoc").is_file():
        raise RuntimeError(
            f"M&S 1996 archive not found at {CELLS_DIR}. "
            f"Run `python comparisons/ms_j7/setup.py` first."
        )

    # Wrapper triggers fig1b() at HOC parse time so both NEURON (live
    # interpreter) and fem_neuron (subprocess parser) see the same
    # cell-construction path.
    wrapper = CELLS_DIR / "_msj7_comparison_wrapper.hoc"

    # Tier-2 fit support: when /tmp/ms_fit_params.json exists, apply the
    # listed scales ONLY on the FEM side (NEURON sees vanilla M&S so the
    # fit target stays paper-faithful). Detected by h being our shim.
    import json as _json
    _is_fem = type(h).__name__ == "_HFacade"
    _fit_path = Path("/tmp/ms_fit_params.json")
    _fit = (
        _json.loads(_fit_path.read_text())
        if (_is_fem and _fit_path.is_file())
        else {}
    )
    _ax_gna = float(_fit.get("axon_gnabar_scale", 1.0))
    _ax_gkv = float(_fit.get("axon_gkv_scale", 1.0))
    _ax_gpas = float(_fit.get("axon_gpas_scale", 1.0))
    _ax_cm = float(_fit.get("axon_cm_scale", 1.0))
    _glob_gna = float(_fit.get("global_gnabar_scale", 1.0))
    # dt-convergence override (used by dt sweeps; fit_ms doesn't set this).
    _dt_override = float(_fit.get("_dt_ms", 0.025))
    # tstop override for long-duration tests.
    _tstop_override = float(_fit.get("_tstop_ms", 5.0))
    # Stim site override: "soma" (default, fig1b's default), "iseg",
    # "hill". Bypasses cable propagation when set to iseg/hill.
    _stim_site_override = str(_fit.get("_stim_site", "")).strip()

    wrapper_lines = [
        'load_file("nrngui.hoc")',
        'load_file("demofig1.hoc")',
        'fig1b()',
        'st.amp = 1.0',
        'st.del = 1',
    ]
    if _stim_site_override in ("iseg", "hill"):
        # Relocate the IClamp from fig1b's default site (soma) to the
        # axon AP-initiation zone. Bypasses cable propagation — useful
        # for diagnosing whether 3D cable loading is preventing AP
        # escape on j7's branched morphology.
        wrapper_lines.append(f'{_stim_site_override} st.loc(0.5)')
    if _is_fem and any(s != 1.0 for s in (_ax_gna, _ax_gkv, _ax_gpas, _ax_cm, _glob_gna)):
        # Order matters: apply global gNa scale to ALL sections FIRST,
        # then explicitly OVERRIDE iseg/hill to the axon-specific value.
        # That way the global scale doesn't double-count on the axon.
        if _glob_gna != 1.0:
            wrapper_lines.append(
                f'forall if (ismembrane("na")) gbar_na = gbar_na * {_glob_gna}'
            )
        # Per-section explicit values for iseg + hill (the AP initiator).
        for sec in ("iseg", "hill"):
            wrapper_lines.append(
                f'{sec} {{ gbar_na = 30000 * {_ax_gna * _glob_gna} }}'
            )
            wrapper_lines.append(
                f'{sec} {{ gbar_kv = 2000 * {_ax_gkv} }}'
            )
            wrapper_lines.append(
                f'{sec} {{ g_pas = (1/30000) * {_ax_gpas} }}'
            )
            wrapper_lines.append(
                f'{sec} {{ cm = 0.75 * {_ax_cm} }}'
            )
    wrapper.write_text("\n".join(wrapper_lines) + "\n")

    try:
        # cwd is already CELLS_DIR (set by the runner via WORKING_DIR). Use
        # the wrapper basename rather than an absolute path: NEURON's
        # ``hoc_Load_file`` resolution flakes on absolute paths in some
        # configurations, and demofig1.hoc internally calls
        # ``xopen("cells/j7.hoc")`` — which only works when the cwd is the
        # M&S cells dir.
        h.load_file(wrapper.name)
    finally:
        wrapper.unlink(missing_ok=True)

    soma = next((s for s in h.allsec() if s.name() == "soma"), None)
    iseg = next((s for s in h.allsec() if s.name() == "iseg"), None)
    hill = next((s for s in h.allsec() if s.name() == "hill"), None)
    if soma is None or iseg is None or hill is None:
        raise RuntimeError("missing soma/iseg/hill after loading fig1b()")

    # DIAG2: V_m at iseg (AP initiator), hill (axon hillock), soma (where
    # NEURON's AP arrives via backprop). Plus NEURON-side comprehensive
    # channel/gate/ion-current state at iseg(0.5) so we can pinpoint
    # which physics step diverges between backends.
    v_vec = h.Vector().record(iseg(0.5)._ref_v)  # primary V_m: iseg
    v_soma = h.Vector().record(soma(0.5)._ref_v)
    v_hill = h.Vector().record(hill(0.5)._ref_v)
    t_vec = h.Vector().record(h._ref_t)
    v_e_rec = record_v_e(h, PROBES_UM)

    # NEURON-only deep instrumentation at iseg(0.5). FEM has no
    # ``_ref_<varname>`` API, so these stay None on the FEM side.
    nrn_state = {}
    seg = iseg(0.5)
    if hasattr(seg, "_ref_m_na"):
        nrn_state["m_na_iseg"] = h.Vector().record(seg._ref_m_na)
        nrn_state["h_na_iseg"] = h.Vector().record(seg._ref_h_na)
        nrn_state["ina_iseg"] = h.Vector().record(seg._ref_ina)
    if hasattr(seg, "_ref_n_kv"):
        nrn_state["n_kv_iseg"] = h.Vector().record(seg._ref_n_kv)
        nrn_state["ik_iseg"] = h.Vector().record(seg._ref_ik)
    soma_seg = soma(0.5)
    if hasattr(soma_seg, "_ref_cai"):
        nrn_state["cai_soma"] = h.Vector().record(soma_seg._ref_cai)
    if hasattr(soma_seg, "_ref_m_ca"):
        nrn_state["m_ca_soma"] = h.Vector().record(soma_seg._ref_m_ca)
        nrn_state["h_ca_soma"] = h.Vector().record(soma_seg._ref_h_ca)
        nrn_state["ica_soma"] = h.Vector().record(soma_seg._ref_ica)
    if hasattr(soma_seg, "_ref_n_kca"):
        nrn_state["n_kca_soma"] = h.Vector().record(soma_seg._ref_n_kca)
    if hasattr(soma_seg, "_ref_n_km"):
        nrn_state["n_km_soma"] = h.Vector().record(soma_seg._ref_n_km)
    if hasattr(soma_seg, "_ref_ina") and "ina_soma" not in nrn_state:
        nrn_state["ina_soma"] = h.Vector().record(soma_seg._ref_ina)

    h.tstop = _tstop_override
    h.dt = _dt_override
    # NB: ``demofig1.hoc`` sets celsius=37 (paper's body-temperature
    # value). DO NOT override here — the HH-style channel kinetics at
    # 6.3°C are too slow for j7 to fire within the demo window.
    #
    # Pass ``h.v_init`` explicitly: NEURON's plain ``h.finitialize()``
    # leaves V_m at the section-default -65 mV regardless of the
    # ``v_init = -70`` set by the HOC (that variable's only used by
    # ``stdinit()`` from the GUI panel). fem_neuron, by contrast,
    # parses v_init=-70 from the HOC and uses it as phi_m_init. So
    # without this we'd have a 5 mV starting-state mismatch that
    # propagates as a 4 mV V_m offset throughout the run.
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
    # Per-segment V_m(t) + segment endpoints for AP-across-space
    # visualization. Available on NEURON; fem_neuron returns None
    # (the FEM solve doesn't naturally yield a per-segment V_m).
    v_seg = v_e_rec.read_v_m_mV()
    if v_seg is not None:
        out["v_seg_mV"] = np.asarray(v_seg)
        out["seg_endpoints_um"] = np.asarray(v_e_rec.seg_endpoints_um)
    # NEURON-only deep state (channel currents, gates, [Ca]_i). On the
    # FEM side these vectors don't populate (no _ref_<varname> API).
    for name, vec in nrn_state.items():
        arr = np.asarray(vec.to_python())
        if arr.size > 0:
            out[name] = arr
    # FEM-only deep state: codegen-mech gates / ASSIGNED currents at
    # sample_dofs (which include iseg(0.5), soma(0.5), hill(0.5) per
    # the v_refs above). Order of sample_dofs follows the order in
    # which Vector.record(seg._ref_v) was called: [iseg, soma, hill].
    fem_mech = getattr(h, "_last_mech_state_xt", None)
    if fem_mech:
        for k, v in fem_mech.items():
            # k is ``_na_m`` etc.; flatten to a JSON-friendly key prefix
            arr = np.asarray(v)
            out[f"fem{k}_xt"] = arr  # shape (n_samples, n_t+1)
        # Sample-position labels in the order Vector.record was called.
        out["fem_sample_labels"] = np.array(["iseg", "soma", "hill"])
    fem_c_i = getattr(h, "_last_c_i_xt", None)
    if fem_c_i is not None:
        out["fem_c_i_xt"] = np.asarray(fem_c_i)  # (n_ions, n_samples, n_t+1)
        ion_names = getattr(h, "_last_ion_names", None)
        if ion_names is not None:
            out["fem_ion_names"] = np.array(list(ion_names))
    # FEM phi_i and phi_e at sample DOFs (V). Lets analysis split V_m
    # and check if uniformity is in phi_i, phi_e, or only in their diff.
    for k in ("_last_phi_i_xt", "_last_phi_e_xt"):
        v = getattr(h, k, None)
        if v is not None:
            out[f"fem{k.replace('_last','')}"] = np.asarray(v)
    # Full-membrane V_m snapshot at end of run.
    snap = getattr(h, "_last_membrane_v_m", None)
    if snap is not None and len(snap) > 0:
        out["fem_membrane_v_m_V"] = np.asarray(snap)
        out["fem_membrane_xyz_um"] = np.asarray(getattr(h, "_last_membrane_xyz_um"))
        out["fem_membrane_tag"] = np.asarray(getattr(h, "_last_membrane_tag"))
    return out
