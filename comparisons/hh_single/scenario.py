"""Hodgkin-Huxley single compartment + IClamp.

A 50 µm × 50 µm soma-only section with NEURON's classic ``hh`` mechanism;
0.4 nA step → single action potential.

Run via ``python comparisons/runner.py hh_single``. The runner calls
``run(h)`` once with NEURON's h and once with fem_neuron's h.
"""
from __future__ import annotations
import numpy as np

META = {
    "title": "HH single compartment, 0.4 nA IClamp at soma(0.5)",
    "site": "soma(0.5)",
    "stim_t_ms": 5.0,
    "fem_config": {
        # Direct solver + LHS reuse stride. HH's gating variables make the
        # LHS time-varying step-to-step, but the channel conductances change
        # slowly relative to dt; reassembling every 10 steps amortizes the
        # factor cost without measurably hurting V_m fidelity.
        "solver": {"direct_solver": True, "reassemble_lhs_every": 10},
        # Tighter ECS box: the default 200 µm pad is generous (good for
        # V_e probes far from the cell) but for a soma-only V_m demo we
        # only need a few cell radii of ECS to stabilise the gauge.
        "mesh": {"ecs_pad_um": 50.0},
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

    stim = h.IClamp(soma(0.5))
    stim.delay = 5.0
    stim.dur = 30.0
    stim.amp = 0.4

    v_vec = h.Vector().record(soma(0.5)._ref_v)
    t_vec = h.Vector().record(h._ref_t)

    h.tstop = 30.0
    h.dt = 0.025
    h.celsius = 6.3
    h.finitialize(-65.0)
    h.continuerun(h.tstop)

    return {
        "t_ms": np.asarray(t_vec.to_python()),
        "v_mV": np.asarray(v_vec.to_python()),
    }
