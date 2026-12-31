"""Five spikes in hh_single's compartment, 20 ms apart.

Does the ion-diffusion shift in V_e (docs/fem_vs_cable.md) build up? Each
spike is set off by a 2 ms pulse. Between pulses the total membrane current
is zero, so the line-source V_e is exactly zero and whatever the FEM shows
near the membrane comes from ion diffusion.

Run via ``python comparisons/runner.py hh_train``.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from fem_neuron.recording import record_v_e

_spec = importlib.util.spec_from_file_location(
    "_hh_single_scenario", Path(__file__).resolve().parents[1] / "hh_single" / "scenario.py")
_single = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_single)

PROBES_UM = _single.PROBES_UM
ONSETS_MS = tuple(5.0 + 20.0 * i for i in range(5))

META = {
    **_single.META,
    "title": "HH single compartment, five 2 ms × 1.5 nA pulses, 20 ms apart",
    "stim_amp_nA": 1.5,
    "stim_dur_ms": 2.0,
}


def run(h) -> dict:
    h.load_file("stdrun.hoc")
    soma = h.Section(name="soma")
    soma.L, soma.diam, soma.Ra, soma.cm, soma.nseg = 50.0, 50.0, 100.0, 1.0, 1
    soma.insert("hh")
    h.pt3dclear(sec=soma)
    for z in (0.0, 50.0):
        h.pt3dadd(0.0, 0.0, z, 50.0, sec=soma)

    stims = []
    for onset in ONSETS_MS:
        stim = h.IClamp(soma(0.5))
        stim.delay, stim.dur, stim.amp = onset, 2.0, 1.5
        stims.append(stim)

    v_vec = h.Vector().record(soma(0.5)._ref_v)
    t_vec = h.Vector().record(h._ref_t)
    v_e_rec = record_v_e(h, PROBES_UM)
    h.tstop = 105.0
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
