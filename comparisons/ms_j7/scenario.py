"""Mainen & Sejnowski 1996 layer-4 spiny stellate (cell j7), fig1b protocol.

Cells live in ``./cells/`` next to this file. They aren't redistributed in
the repo — run ``python comparisons/ms_j7/setup.py`` once to fetch from
ModelDB 2488 and compile the NMODL mechanisms.

The fig1b stimulus is a 0.07 nA step at the soma, on from t=5 ms; the
original protocol runs 1 s, we shorten to 50 ms. Records V_m at
``soma(0.5)`` and V_e at two ECS probes 50 µm and 200 µm from the
cell's bounding-box centre.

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
    "title": "M&S 1996 j7 (L4 spiny stellate), fig1b 50 ms",
    "site": "soma(0.5)",
    "stim_t_ms": 5.0,
    "probe_labels": ("50 µm", "200 µm"),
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

    h.tstop = 50.0
    h.dt = 0.025
    h.celsius = 6.3
    h.finitialize()
    h.continuerun(h.tstop)

    return {
        "t_ms": np.asarray(t_vec.to_python()),
        "v_mV": np.asarray(v_vec.to_python()),
        "v_e_uV": v_e_rec.read(),
        "probes_um": np.asarray(PROBES_UM),
    }
