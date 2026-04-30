"""Hodgkin-Huxley cable + IClamp at one end → propagating AP.

A 500 µm × 2 µm axon-like cable with 21 segments, HH everywhere. A
brief 1 ms × 1 nA pulse at sec(0) (z=0) triggers an AP at one end; we
record V_m at the middle (sec(0.5), z=250) and V_e probes radially out
from the same axial position. As the AP propagates past the midpoint
the V_e signal shows a biphasic deflection (Na sink then K source) —
the classic LSA dipole signature that a single-compartment cell can't
produce by KCL.

Run via ``python comparisons/runner.py hh_cable``.
"""
from __future__ import annotations
import numpy as np
from fem_neuron.recording import record_v_e

# 12 log-spaced radial probes from r=4 µm (just outside membrane,
# d=1 µm) to r=120 µm. With ``ecs_pad_um=300`` the wall sits at
# r=301 µm, so r/r_wall ≤ 0.40 — slightly past the M1-validated 0.2
# clean zone for the outer probe but acceptable here because we care
# about the transient AP signature, not the steady-state amplitude.
import numpy as _np
PROBES_UM = tuple(
    (float(r), 0.0, 250.0) for r in _np.geomspace(4.0, 120.0, 12)
)
del _np

META = {
    "title": "HH cable, 1 ms × 1 nA pulse at sec(0) → propagating AP",
    "site": "soma(0.5)",  # cable middle, z=250
    "stim_t_ms": 5.0,
    "stim_amp_nA": 1.0,
    "stim_dur_ms": 1.0,
    "fem_config": {
        "solver": {"direct_solver": True, "reassemble_lhs_every": 10},
        "mesh": {
            "ecs_pad_um": 300.0,
            "h_outer_um": 20.0,
            "grade_distance_um": 120.0,
            "primitive_shape": "polygonal_prism",
        },
    },
}


def run(h) -> dict:
    h.load_file("stdrun.hoc")

    soma = h.Section(name="soma")
    soma.L = 500.0
    soma.diam = 2.0
    soma.Ra = 100.0
    soma.cm = 1.0
    soma.nseg = 21
    soma.insert("hh")

    # See passive_cylinder/scenario.py — eagerly cast geometry args
    # to plain floats; NEURON's HOC-attribute proxy aliases differently.
    L = float(soma.L)
    diam = float(soma.diam)
    h.pt3dclear(sec=soma)
    h.pt3dadd(0.0, 0.0, 0.0, diam, sec=soma)
    h.pt3dadd(0.0, 0.0, L, diam, sec=soma)

    # Brief pulse at one end to trigger an AP that propagates toward the
    # other end. 1 ms × 1 nA is well above HH threshold for this cable.
    stim = h.IClamp(soma(0.0))
    stim.delay = 5.0
    stim.dur = 1.0
    stim.amp = 1.0

    v_vec = h.Vector().record(soma(0.5)._ref_v)
    t_vec = h.Vector().record(h._ref_t)
    v_e_rec = record_v_e(h, PROBES_UM)

    h.tstop = 20.0
    h.dt = 0.025
    h.celsius = 6.3
    h.finitialize(-65.0)
    h.continuerun(h.tstop)

    return {
        "t_ms": np.asarray(t_vec.to_python()),
        "v_mV": np.asarray(v_vec.to_python()),
        "v_e_uV": v_e_rec.read(),
        "probes_um": np.asarray(PROBES_UM),
    }
