"""Blue Brain Project L5 thick-tufted pyramidal cell (L5_TTPC1_cADpyr232_1),
somatic pulse.

Run ``python comparisons/bbp_l5_ttpc1/setup.py`` once to fetch the cell
from the Neocortical Microcircuit portal and compile its mechanisms. The
cell is built by its own template (Import3d from the .asc file, axon
replaced by two 30 µm stubs), without synapses, at 34 °C.

Protocol: 1.9 nA × 5 ms at soma(0.5) from t=2 ms, as for hay2011 (one
somatic spike), v_init = -71.2 mV (the soma's resting potential).

Run via ``python comparisons/runner.py bbp_l5_ttpc1``.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from fem_neuron.recording import record_v_e

CELLS_DIR = (Path(__file__).parent / "cells").resolve()
WORKING_DIR = CELLS_DIR

PROBES_UM = tuple((float(r), 0.0, 0.0) for r in np.geomspace(20.0, 300.0, 12))

STIM_DELAY_MS, STIM_DUR_MS, STIM_AMP_NA = 2.0, 5.0, 1.9
V_INIT_MV = -71.2
# Heading of the traced axon's first 26 µm in the .asc file.
AXON_DIR = np.array([4.8, -25.5, 5.1]) / np.linalg.norm([4.8, -25.5, 5.1])
# FEM_TSTOP_MS shortens the run (e.g. a smoke test on the cached mesh).
TSTOP_MS = float(os.environ.get("FEM_TSTOP_MS", "12.0"))
APICAL_SITE = "apic[64]"

META = {
    "title": "BBP L5 TTPC1 — 1.9 nA × 5 ms at soma",
    "site": "soma(0.5)",
    "stim_t_ms": STIM_DELAY_MS,
    "stim_amp_nA": STIM_AMP_NA,
    "stim_dur_ms": STIM_DUR_MS,
    "v_e_t_radii_um": (40.0, 100.0),
    "fem_config": {
        # Reassemble the matrix only when V_m has moved > 1 mV.
        "solver": {"direct_solver": True,
                   "reassemble_lhs_every": 1000, "reassemble_lhs_dv_mV": 1.0},
        # 100/Ra. Straightened sections keep their axial resistance and
        # get NEURON's membrane area.
        # The cell's HOC sets ek=-85, ena=50; use them as NEURON does.
        "bio": {"axial_conductivity_scale": 1.0, "reversal_source": "nmodl_assigned",
                "match_membrane_area": "all", "match_axial_profile": True, "match_membrane_profile": True},
        "mesh": {
            "primitive_shape": "polygonal_prism",
            "simplify_pt3d_polyline": True,
            # Join children to their parent's simplified (chord) polyline
            # when straightening the parent leaves a gap.
            "disconnected_ics_max_bridge_um": 50.0,
            "joint_overlap": "all",
            # Three pairs of dendrites touch: two because sections are
            # straightened, one in the reconstruction itself.
            "min_clearance_um": 1.0,
            "refined_section_diam_threshold_um": 0.0,
            # Walls at 0 V, 4 mm away; elements grow 0.67 µm per µm from
            # the membrane.
            "ecs_pad_um": 4000.0,
            "h_outer_um": 800.0,
            "grade_distance_um": 1200.0,
            "h_membrane_um": 1.5,
            "optimize_threshold": 0.05,
        },
    },
}


def _wrapper_hoc() -> str:
    return "\n".join([
        'load_file("nrngui.hoc")',
        'load_file("import3d.hoc")',
        'load_file("constants.hoc")',
        'load_file("morphology.hoc")',
        'load_file("biophysics.hoc")',
        'load_file("template.hoc")',
        "objref cell, st",
        "cell = new cADpyr232_L5_TTPC1_0fb1ca4724(0)",
        "diam_ax = cell.axon[0].diam",   # both stubs
        # The axon stubs have no 3D points, and define_shape() runs them up
        # the apical trunk, where the mesher fuses the two. Attach them to
        # the soma's lower end instead, along the traced axon. NEURON's
        # spike peaks move by at most 0.03 mV.
        "cell.axon[0] disconnect()",
        "cell.soma[0] connect cell.axon[0](0), 0",
        "cell.soma[0] { sx = x3d(0)  sy = y3d(0)  sz = z3d(0) }",
        *(f"cell.axon[{i}] {{ pt3dclear() " + " ".join(
            "pt3dadd(sx + {:.4f}, sy + {:.4f}, sz + {:.4f}, diam_ax)".format(*(AXON_DIR * 30.0 * k))
            for k in (i, i + 0.5, i + 1)) + " }" for i in (0, 1)),
        "cell.soma st = new IClamp(0.5)",
        f"st.del = {STIM_DELAY_MS}",
        f"st.dur = {STIM_DUR_MS}",
        f"st.amp = {STIM_AMP_NA}",
    ]) + "\n"


def _find(h, suffix: str):
    """Section whose name ends with ``suffix`` (template sections are
    named like ``cADpyr232_…[0].soma[0]``)."""
    for s in h.allsec():
        name = s.name()
        if name == suffix or name.endswith("." + suffix) or name.endswith("." + suffix + "[0]"):
            return s
    raise RuntimeError(f"no section matching {suffix!r}")


def run(h) -> dict:
    if not (CELLS_DIR / "template.hoc").is_file():
        raise RuntimeError(
            f"BBP cell not found at {CELLS_DIR}. "
            f"Run `python comparisons/bbp_l5_ttpc1/setup.py` first."
        )
    wrapper = CELLS_DIR / "_bbp_comparison_wrapper.hoc"
    wrapper.write_text(_wrapper_hoc())
    try:
        h.load_file(wrapper.name)
    finally:
        wrapper.unlink(missing_ok=True)

    soma, axon, apic = _find(h, "soma"), _find(h, "axon[0]"), _find(h, APICAL_SITE)
    v_soma = h.Vector().record(soma(0.5)._ref_v)
    v_axon = h.Vector().record(axon(0.5)._ref_v)
    v_apic = h.Vector().record(apic(0.5)._ref_v)
    # Every section's midpoint, for V_m maps.
    site_names = [s.name() for s in h.allsec()]
    site_vecs = [h.Vector().record(s(0.5)._ref_v) for s in h.allsec()]
    t_vec = h.Vector().record(h._ref_t)
    v_e_rec = record_v_e(h, PROBES_UM)

    h.tstop = float(os.environ.get("FEM_TSTOP_MS", TSTOP_MS))
    h.dt = 0.025
    h.finitialize(V_INIT_MV)
    h.continuerun(h.tstop)

    return {
        "t_ms": np.asarray(t_vec.to_python()),
        "v_mV": np.asarray(v_soma.to_python()),
        "v_axon_mV": np.asarray(v_axon.to_python()),
        "v_apic_mV": np.asarray(v_apic.to_python()),
        "v_e_uV": v_e_rec.read(),
        "probes_um": np.asarray(PROBES_UM),
        "v_sites_mV": np.array([v.to_python() for v in site_vecs]),
        "site_names": np.array(site_names),
    }
