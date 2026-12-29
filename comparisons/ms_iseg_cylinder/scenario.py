"""M&S na+kv+pas on a single cylinder at the paper's iseg densities
(gNa=30000, gKv=2000 pS/µm²): checks the codegen-translated M&S channels
in isolation from j7's morphology.

Geometry: 100 µm × 2 µm cylinder (iseg-like thinness, longer for
cable propagation). Inserts M&S na, kv, pas. Stim: 1 ms × 1 nA at
sec(0); record at sec(0.5).

Uses celsius=37 (M&S body temperature, matches their kinetics).

Reuses the M&S cells dir as WORKING_DIR so the codegen-translated
mechanisms (./cells/_fem_neuron_generated/) and NEURON-side
nrnivmodl shared libraries (./cells/arm64/) are discoverable.

Run via ``python comparisons/runner.py ms_iseg_cylinder``.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from fem_neuron.recording import record_v_e

CELLS_DIR = (
    Path(__file__).parent.parent / "ms_j7" / "cells"
).resolve()
WORKING_DIR = CELLS_DIR

PROBES_UM = tuple(
    (float(r), 0.0, 50.0) for r in (4.0, 20.0, 60.0, 120.0)
)

META = {
    "title": "M&S iseg-style cylinder, na+kv+pas only",
    "site": "soma(0.5)",
    "stim_t_ms": 5.0,
    "stim_amp_nA": 1.0,
    "stim_dur_ms": 1.0,
    "v_e_t_radii_um": (4.0, 60.0),
    "fem_config": {
        # Reuse the matrix until V_m has moved 1 mV anywhere.
        "solver": {
            "direct_solver": True,
            "reassemble_lhs_every": 1000,
            "reassemble_lhs_dv_mV": 1.0,
        },
        "bio": {
            "match_membrane_area": "all",  # NEURON has no end caps
            "axial_conductivity_scale": 0.667,  # 100/Ra
            # NEURON uses its default ena=50 / ek=-77 here (nothing sets them).
            "reversal_source": "nmodl_assigned",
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
    soma.L = 100.0
    soma.diam = 2.0
    soma.Ra = 150.0  # matches M&S
    soma.cm = 0.75   # matches M&S iseg
    soma.nseg = 11
    soma.insert("na")
    soma.insert("kv")
    soma.insert("pas")
    for seg in soma:
        seg.gbar_na = 30000.0  # pS/µm²
        seg.gbar_kv = 2000.0
        seg.g_pas = 1.0 / 30000.0  # M&S iseg leak
        seg.e_pas = -70.0

    L = float(soma.L)
    diam = float(soma.diam)
    h.pt3dclear(sec=soma)
    h.pt3dadd(0.0, 0.0, 0.0, diam, sec=soma)
    h.pt3dadd(0.0, 0.0, L, diam, sec=soma)

    stim = h.IClamp(soma(0.0))
    stim.delay = 5.0
    stim.dur = 1.0
    stim.amp = 1.0

    v_vec = h.Vector().record(soma(0.5)._ref_v)
    t_vec = h.Vector().record(h._ref_t)
    v_e_rec = record_v_e(h, PROBES_UM)

    h.tstop = 20.0
    h.dt = 0.025
    h.celsius = 37.0  # M&S body temperature
    h.finitialize(-70.0)
    h.continuerun(h.tstop)

    return {
        "t_ms": np.asarray(t_vec.to_python()),
        "v_mV": np.asarray(v_vec.to_python()),
        "v_e_uV": v_e_rec.read(),
        "probes_um": np.asarray(PROBES_UM),
    }
