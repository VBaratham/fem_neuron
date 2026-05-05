"""M&S na+kv+pas on a single cylinder — does the codegen-translated
M&S channel set produce clean AP+AHP, or only when in cgx's hand-written
HH form? Diagnoses whether j7's plateau-without-AHP is:

  (a) the codegen na/kv channels behaving differently from cgx's HH, or
  (b) j7's multi-section morphology + cable load.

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
import json as _json
import numpy as np
from fem_neuron.recording import record_v_e

CELLS_DIR = (
    Path(__file__).parent.parent / "ms_j7" / "cells"
).resolve()
WORKING_DIR = CELLS_DIR

# Read fit-style params if set (lets us reuse the same JSON-driven knob).
_FIT_PATH = Path("/tmp/ms_fit_params.json")
_FIT = _json.loads(_FIT_PATH.read_text()) if _FIT_PATH.is_file() else {}

# Default to vanilla M&S iseg densities. Tier 5 used effective ×10 Na,
# ×0.1 Kv at iseg. Map fit knobs to per-section settings on the cylinder.
_GNA_SCALE = float(_FIT.get("axon_gnabar_scale", 1.0)) * float(_FIT.get("global_gnabar_scale", 1.0))
_GKV_SCALE = float(_FIT.get("axon_gkv_scale", 1.0))
_DT_MS = float(_FIT.get("_dt_ms", 0.025))
_TSTOP_MS = float(_FIT.get("_tstop_ms", 20.0))
_PICARD_MAX = int(_FIT.get("_picard_max_iters", 0))
_CN_HALF = bool(_FIT.get("_cn_half_step", False))
_CN_IMPLICIT_G = bool(_FIT.get("_cn_implicit_g", False))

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
        "solver": {
            "direct_solver": True,
            "reassemble_lhs_every": 10,
            "picard_max_iters": _PICARD_MAX,
            "cn_half_step": _CN_HALF,
            "cn_implicit_g": _CN_IMPLICIT_G,
        },
        "bio": {
            "axial_conductivity_scale": 0.53,  # match j7's cable scaling
        },
        "mesh": {
            "ecs_pad_um": 200.0,
            "h_outer_um": 30.0,
            "grade_distance_um": 100.0,
            "primitive_shape": "polygonal_prism",
            "h_membrane_um": 1.5,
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
        seg.gbar_na = 30000.0 * _GNA_SCALE  # pS/µm²
        seg.gbar_kv = 2000.0 * _GKV_SCALE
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

    h.tstop = _TSTOP_MS
    h.dt = _DT_MS
    h.celsius = 37.0  # M&S body temperature
    h.finitialize(-70.0)
    h.continuerun(h.tstop)

    return {
        "t_ms": np.asarray(t_vec.to_python()),
        "v_mV": np.asarray(v_vec.to_python()),
        "v_e_uV": v_e_rec.read(),
        "probes_um": np.asarray(PROBES_UM),
    }
