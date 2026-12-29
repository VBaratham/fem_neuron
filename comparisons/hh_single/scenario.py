"""Hodgkin-Huxley single compartment + IClamp.

A 50 µm × 50 µm soma-only section with NEURON's classic ``hh`` mechanism;
0.4 nA step → single action potential. Records V_m at the soma centre
and V_e at two ECS probes 30 µm and 75 µm radially from the soma axis,
both at the soma's mid-axial plane.

Run via ``python comparisons/runner.py hh_single``.
"""
from __future__ import annotations
import numpy as np
from fem_neuron.recording import record_v_e

# 12 log-spaced radial probes from just outside the soma surface
# (r=25 µm) to a clean-zone limit. With ``ecs_pad_um=500`` the box
# wall sits at r=525 µm; probes capped at r=100 µm stay below
# r/r_wall = 0.20 where Dirichlet wall-pulldown is negligible (M1 BC
# comparison data, ``experiments/m1_v_e_bc_comparison.py``). All at
# z=25 (soma's mid-axial plane via the pt3d below).
import numpy as _np
PROBES_UM = tuple(
    (float(r), 0.0, 25.0) for r in _np.geomspace(28.0, 100.0, 12)
)
del _np

META = {
    "title": "HH single compartment, 0.4 nA IClamp at soma(0.5)",
    "site": "soma(0.5)",
    # 5 ms pre-stim baseline. The codegen-HH backend uses NEURON's
    # gl=3 S/m² leak so τ_m ≈ 3.3 ms; 5 ms is enough for both backends
    # to settle. (Earlier this was set to 50 ms because cgx-handwritten
    # HH had a 5x smaller leak and τ_m ≈ 15 ms.)
    "stim_t_ms": 5.0,
    "stim_amp_nA": 0.4,
    "stim_dur_ms": 30.0,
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
    h.load_file("stdrun.hoc")  # h.tstop / h.continuerun live in stdrun

    soma = h.Section(name="soma")
    soma.L = 50.0
    soma.diam = 50.0
    soma.Ra = 100.0
    soma.cm = 1.0
    soma.nseg = 1
    soma.insert("hh")

    # See passive_cylinder/scenario.py — float() the geometry args before
    # handing them to pt3dadd; NEURON's HOC-wrapped attributes behave
    # subtly different from plain Python floats.
    L = float(soma.L)
    diam = float(soma.diam)
    h.pt3dclear(sec=soma)
    h.pt3dadd(0.0, 0.0, 0.0, diam, sec=soma)
    h.pt3dadd(0.0, 0.0, L, diam, sec=soma)

    stim = h.IClamp(soma(0.5))
    stim.delay = 5.0  # see META["stim_t_ms"]
    stim.dur = 30.0
    stim.amp = 0.4

    v_vec = h.Vector().record(soma(0.5)._ref_v)
    t_vec = h.Vector().record(h._ref_t)
    v_e_rec = record_v_e(h, PROBES_UM)

    h.tstop = 30.0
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
