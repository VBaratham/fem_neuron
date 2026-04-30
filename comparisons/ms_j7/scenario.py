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
import os
from pathlib import Path
import numpy as np
from fem_neuron.recording import record_v_e

CELLS_DIR = (Path(__file__).parent / "cells").resolve()

# 12 log-spaced radial probes from 30 µm to 700 µm in the cell's HOC
# frame, all at z=0. j7's soma sits near (0,0,0) in the ModelDB cell
# file so x is the relevant radial coordinate.
import numpy as _np
PROBES_UM = tuple(
    (float(r), 0.0, 0.0) for r in _np.geomspace(30.0, 700.0, 12)
)
del _np

# The runner cd's here BEFORE importing neuron so NEURON's HOC path
# resolution (which latches the cwd at import time) finds demofig1.hoc
# and friends.
WORKING_DIR = CELLS_DIR

META = {
    "title": "M&S 1996 j7 (L4 spiny stellate), fig1b 40 ms @ 0.07 nA, 37°C",
    "site": "soma(0.5)",
    "stim_t_ms": 5.0,
    "stim_amp_nA": 0.07,
    "stim_dur_ms": 900.0,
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
        "solver": {"direct_solver": True, "reassemble_lhs_every": 10},
        "mesh": {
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
            # Keep the validated 1.5 µm h_membrane default. Variant-A
            # (h_membrane=3.0) speedup is unproven on M&S; revisit
            # after this paper-faithful run lands so we can compare
            # AP timing/peak directly against a ground-truth baseline.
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
    wrapper.write_text(
        'load_file("nrngui.hoc")\n'
        'load_file("demofig1.hoc")\n'
        'fig1b()\n'
    )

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
    if soma is None:
        raise RuntimeError("no 'soma' section found after loading fig1b()")

    v_vec = h.Vector().record(soma(0.5)._ref_v)
    t_vec = h.Vector().record(h._ref_t)
    v_e_rec = record_v_e(h, PROBES_UM)

    h.tstop = 40.0
    h.dt = 0.025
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

    return {
        "t_ms": np.asarray(t_vec.to_python()),
        "v_mV": np.asarray(v_vec.to_python()),
        "v_e_uV": v_e_rec.read(),
        "probes_um": np.asarray(PROBES_UM),
    }
