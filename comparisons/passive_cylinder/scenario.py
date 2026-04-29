"""Passive cylinder + IClamp.

A 1000 µm × 10 µm passive cable (Rm=10 kΩ·cm², Ra=100 Ω·cm, Cm=1 µF/cm²);
0.5 nA step at the midpoint. Records V_m at the midpoint and V_e at two
ECS probes (25 µm and 100 µm radially out from the cable axis at z=0).

Run via ``python comparisons/runner.py passive_cylinder``.
"""
from __future__ import annotations
import numpy as np
from fem_neuron.recording import record_v_e

# V_e probe positions in the cylinder's own frame: cable along z,
# centered at z=0. NEURON gets the same frame via the explicit pt3d
# below; fem_neuron's branched mesher also lays single-section cables
# along z so the two coordinate systems match.
PROBES_UM = (
    (25.0, 0.0, 0.0),
    (100.0, 0.0, 0.0),
)

META = {
    "title": "Passive cylinder, 0.5 nA IClamp at soma(0.5)",
    "site": "soma(0.5)",
    "stim_t_ms": 5.0,
    "probe_labels": ("25 µm radial", "100 µm radial"),
    "fem_config": {
        # MUMPS factor cost is small for this <2k-DOF mesh and matches the
        # branched-cell path used by the M&S scenario. reuse_lhs_matrix=True
        # is safe here because the LHS for a purely linear passive problem
        # never changes step-to-step.
        "solver": {"direct_solver": True, "reuse_lhs_matrix": True},
    },
    # Known regression: ``iclamp_method`` defaults to ``neumann``, which on
    # a single-section passive scenario distributes the injected current
    # uniformly across the WHOLE soma membrane (gamma_tag = TAG_MEMBRANE).
    # That preserves V_m fidelity vs the cable equation (Δ ~0.2 mV) but
    # gives a near-zero phi_e gradient — so ``fem_neuron`` V_e at the
    # probes reads ~0 µV vs NEURON LSA's expected ~1 µV. Switching to
    # ``iclamp_method = "bulk_source"`` recovers V_e but introduces a ~7 mV
    # V_m offset; localised Neumann (apply current on a small facet
    # sub-region rather than the whole membrane tag) is the proper fix.
}


def run(h) -> dict:
    h.load_file("stdrun.hoc")  # h.tstop / h.continuerun live in stdrun

    soma = h.Section(name="soma")
    soma.L = 1000.0
    soma.diam = 10.0
    soma.Ra = 100.0
    soma.cm = 1.0
    soma.nseg = 21
    soma.insert("pas")
    for seg in soma:
        seg.pas.g = 1.0 / 10000.0
        seg.pas.e = -70.0

    # Anchor the cable along z, centered at the origin, so the
    # NEURON-side LSA and fem_neuron's 3D mesh share a coordinate frame.
    # NB: ``float(soma.L)`` — NEURON's HocObject wrapper makes
    # ``soma.L / 2.0`` behave subtly differently from a plain float when
    # passed to pt3dadd; the simulation V_m comes out wrong (we saw
    # -38 mV vs the cable-equation prediction of -53 mV at 50 ms).
    half_L = float(soma.L) / 2.0
    diam = float(soma.diam)
    h.pt3dclear(sec=soma)
    h.pt3dadd(0.0, 0.0, -half_L, diam, sec=soma)
    h.pt3dadd(0.0, 0.0, +half_L, diam, sec=soma)

    stim = h.IClamp(soma(0.5))
    stim.delay = 5.0
    stim.dur = 50.0
    stim.amp = 0.5

    v_vec = h.Vector().record(soma(0.5)._ref_v)
    t_vec = h.Vector().record(h._ref_t)
    v_e_rec = record_v_e(h, PROBES_UM)

    h.tstop = 50.0
    h.dt = 0.025
    h.celsius = 6.3
    h.finitialize(-70.0)
    h.continuerun(h.tstop)

    return {
        "t_ms": np.asarray(t_vec.to_python()),
        "v_mV": np.asarray(v_vec.to_python()),
        "v_e_uV": v_e_rec.read(),
        "probes_um": np.asarray(PROBES_UM),
    }
