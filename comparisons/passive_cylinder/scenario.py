"""Passive cylinder + IClamp.

A 1000 µm × 10 µm passive cable (Rm=10 kΩ·cm², Ra=100 Ω·cm, Cm=1 µF/cm²);
0.5 nA step at the midpoint, recorded at the same point.

Run via ``python comparisons/runner.py passive_cylinder``. The runner
calls ``run(h)`` once with NEURON's h and once with fem_neuron's h.
"""
from __future__ import annotations
import numpy as np

META = {
    "title": "Passive cylinder, 0.5 nA IClamp at soma(0.5)",
    "site": "soma(0.5)",
    "stim_t_ms": 5.0,
    "fem_config": {
        # MUMPS factor cost is small for this <2k-DOF mesh and matches the
        # branched-cell path used by the M&S scenario. reuse_lhs_matrix=True
        # is safe here because the LHS for a purely linear passive problem
        # never changes step-to-step.
        "solver": {"direct_solver": True, "reuse_lhs_matrix": True},
    },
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

    stim = h.IClamp(soma(0.5))
    stim.delay = 5.0
    stim.dur = 50.0
    stim.amp = 0.5

    v_vec = h.Vector().record(soma(0.5)._ref_v)
    t_vec = h.Vector().record(h._ref_t)

    h.tstop = 50.0
    h.dt = 0.025
    h.celsius = 6.3
    h.finitialize(-70.0)
    h.continuerun(h.tstop)

    return {
        "t_ms": np.asarray(t_vec.to_python()),
        "v_mV": np.asarray(v_vec.to_python()),
    }
