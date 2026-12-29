"""Hodgkin-Huxley cylinder + IClamp at one end → propagating AP.

A 500 µm × 2 µm axon-like cylinder with 21 segments, HH everywhere. A
brief 1 ms × 1 nA pulse at sec(0) (z=0) triggers an AP at one end; we
record V_m at the middle (sec(0.5), z=250) and V_e probes radially out
from the same axial position. As the AP propagates past the midpoint
the V_e signal shows a biphasic deflection (Na sink then K source) —
the classic LSA dipole signature that a single-compartment cell can't
produce by KCL.

Run via ``python comparisons/runner.py hh_cylinder``.
"""
from __future__ import annotations
import numpy as np
from fem_neuron.recording import record_v_e

# 14 log-spaced radial probes from r=4 µm (just outside membrane,
# d=1 µm) to r=300 µm. We extend well past r≈90 µm where the FEM/LSA
# ratio crossed 1 in the smaller-box run, to confirm LSA's near-field
# overshoot vs LSA-FEM agreement in the far field. ``ecs_pad_um=1500``
# keeps r/r_wall ≤ 0.20 across all probes.
import numpy as _np
PROBES_UM = tuple(
    (float(r), 0.0, 250.0) for r in _np.geomspace(4.0, 300.0, 14)
)
del _np

META = {
    "title": "HH cylinder, 1 ms × 1 nA pulse at sec(0) → propagating AP",
    "site": "soma(0.5)",  # cable middle, z=250
    "stim_t_ms": 5.0,
    "stim_amp_nA": 1.0,
    "stim_dur_ms": 1.0,
    # Pin the V_e(t) panels to the canonical near (just outside membrane)
    # and mid (one dipole-extent) radii, so extending probes out to
    # r=300 µm to confirm LSA convergence doesn't change which two
    # traces show up in the time-series panels.
    "v_e_t_radii_um": (4.0, 120.0),
    "fem_config": {
        # Reuse the matrix until V_m has moved 1 mV anywhere.
        "solver": {
            "direct_solver": True,
            "reassemble_lhs_every": 1000,
            "reassemble_lhs_dv_mV": 1.0,
        },
        "bio": {
            "match_membrane_area": "all",  # NEURON has no end caps
        },
        # Walls at 0 V, 4 mm away; elements grow 0.33 µm per µm from the
        # membrane. V_e within a few percent (tests/test_ecs_far_field.py).
        "mesh": {
            "ecs_pad_um": 4000.0,
            "h_outer_um": 800.0,
            "grade_distance_um": 2400.0,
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
