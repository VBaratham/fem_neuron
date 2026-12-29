"""Minimal two-section pas-only test for branched-mesher fragment behaviour.

Goal: isolate whether ``gmsh.fragment(soma, axon)`` with two cylinders of
very different diameters preserves the cable equation's effective axial
impedance. Single-section cylinder tests (``passive_cylinder``,
``hh_cylinder``) pass because they never exercise fragment-merge. M&S
j7 (87 sections, many junctions) fails. This is the missing rung in
between.

Geometry: a fat "soma proxy" (diam=20 µm, L=20 µm, oriented along z) and
a thin "axon proxy" (diam=2 µm, L=20 µm, oriented along y) connected
end-to-axis the same way M&S's hill connects to soma — axon's "0 end"
sits at the soma's central axis at z=10 (soma midheight). pt3d is set
explicitly so both backends see identical geometry.

Pas only with 0.1 nA at the soma. Records V_m at four positions: soma
midpoint (axis at z=10), axon midpoint (y=10), and two intermediate
points along the axon.

NEURON cable analytical: at steady state with infinite-cable boundary
condition at the axon end, V_m at the axon-soma junction sits between
soma and the axon decay. The expected V_m gradient soma→axon should
follow ``λ = sqrt(d × Rm / (4 × Ra))`` ≈ 158 µm for d=2 µm,
Rm=30000 Ω·cm², Ra=150 Ω·cm — much longer than the axon's 20 µm length,
so the axon stays close to soma's V_m at steady state, with a small
gradient driven by the soma-axon cross-section ratio.

Run via ``python comparisons/runner.py two_section``.
"""
from __future__ import annotations
import numpy as np
from fem_neuron.recording import record_v_e

# Two ECS probes for V_e (just so the runner's overlay panels render —
# the V_e content isn't the test focus).
PROBES_UM = (
    (50.0, 0.0, 10.0),
    (100.0, 0.0, 10.0),
)

META = {
    "title": "two-section pas test (fat soma + thin axon)",
    "site": "axon(0.5)",
    "stim_t_ms": 1.0,
    "stim_amp_nA": 0.1,
    "stim_dur_ms": 5.0,
    "v_e_t_radii_um": (50.0, 100.0),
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
    soma.L = 20.0
    soma.diam = 20.0
    soma.Ra = 150.0
    soma.cm = 1.0
    soma.nseg = 5
    soma.insert("pas")
    for seg in soma:
        seg.pas.g = 1.0 / 30000.0
        seg.pas.e = -70.0
    L_soma = float(soma.L)
    diam_soma = float(soma.diam)
    h.pt3dclear(sec=soma)
    h.pt3dadd(0.0, 0.0, 0.0, diam_soma, sec=soma)
    h.pt3dadd(0.0, 0.0, L_soma, diam_soma, sec=soma)

    axon = h.Section(name="axon")
    axon.L = 500.0  # ≈ 0.5 × λ at d=2 µm, gives ~3 mV cable gradient
    axon.diam = 2.0
    axon.Ra = 150.0
    axon.cm = 1.0
    axon.nseg = 25
    axon.insert("pas")
    for seg in axon:
        seg.pas.g = 1.0 / 30000.0
        seg.pas.e = -70.0
    L_axon = float(axon.L)
    diam_axon = float(axon.diam)
    # axon connects to soma(0.5); pt3d places axon along +y from soma's axis
    # at z=L_soma/2 (= soma's midheight) — same convention as M&S hill.
    h.pt3dclear(sec=axon)
    h.pt3dadd(0.0, 0.0, L_soma / 2.0, diam_axon, sec=axon)
    h.pt3dadd(0.0, L_axon, L_soma / 2.0, diam_axon, sec=axon)
    axon.connect(soma(0.5))

    stim = h.IClamp(soma(0.5))
    stim.delay = 1.0
    stim.dur = 5.0
    stim.amp = 0.1

    # V_m at multiple positions along the axon + soma midpoint.
    v_axon_mid = h.Vector().record(axon(0.5)._ref_v)  # axon midpoint
    v_soma_mid = h.Vector().record(soma(0.5)._ref_v)  # soma midpoint
    v_axon_near = h.Vector().record(axon(0.05)._ref_v)  # axon near soma
    v_axon_far = h.Vector().record(axon(0.95)._ref_v)   # axon far end
    t_vec = h.Vector().record(h._ref_t)
    v_e_rec = record_v_e(h, PROBES_UM)

    h.tstop = 5.0
    h.dt = 0.025
    h.celsius = 6.3
    h.finitialize(-70.0)
    h.continuerun(h.tstop)

    out = {
        "t_ms": np.asarray(t_vec.to_python()),
        "v_mV": np.asarray(v_axon_mid.to_python()),  # primary
        "v_e_uV": v_e_rec.read(),
        "probes_um": np.asarray(PROBES_UM),
        "v_soma_mV": np.asarray(v_soma_mid.to_python()),
        "v_axon_near_mV": np.asarray(v_axon_near.to_python()),
        "v_axon_far_mV": np.asarray(v_axon_far.to_python()),
    }
    # Per-segment V_m + endpoints (NEURON only)
    v_seg = v_e_rec.read_v_m_mV()
    if v_seg is not None:
        out["v_seg_mV"] = np.asarray(v_seg)
        out["seg_endpoints_um"] = np.asarray(v_e_rec.seg_endpoints_um)
    # FEM-only diagnostics
    for k in ("_last_phi_i_xt", "_last_phi_e_xt"):
        v = getattr(h, k, None)
        if v is not None:
            out[f"fem{k.replace('_last','')}"] = np.asarray(v)
    snap = getattr(h, "_last_membrane_v_m", None)
    if snap is not None and len(snap) > 0:
        out["fem_membrane_v_m_V"] = np.asarray(snap)
        out["fem_membrane_xyz_um"] = np.asarray(getattr(h, "_last_membrane_xyz_um"))
        out["fem_membrane_tag"] = np.asarray(getattr(h, "_last_membrane_tag"))
    return out
