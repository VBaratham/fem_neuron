"""NEURON reference simulator for the validation suite.

A thin helper that drives `from neuron import h` (the *real* NEURON, not our
shim) to produce gold-standard cable-equation traces we can compare against.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PassiveCylinderResult:
    t_ms: np.ndarray            # time vector
    v_mV: np.ndarray            # shape (n_record_sites, n_t); membrane potential
    x_um: np.ndarray            # recording-site positions along the cylinder
    v_steady_mV: np.ndarray     # steady-state V at each x (last sample)
    imem_recording: object | None = None  # SegmentImemRecording if record_imem=True


def simulate_passive_cylinder_step(
    *,
    L_um: float,
    d_um: float,
    Ra_ohm_cm: float = 100.0,
    Rm_ohm_cm2: float = 10_000.0,
    Cm_uF_cm2: float = 1.0,
    e_pas_mV: float = -65.0,
    nseg: int = 101,
    I0_nA: float = 0.1,
    t_inj_start_ms: float = 1.0,
    t_inj_end_ms: float = 1000.0,
    t_stop_ms: float = 1000.0,
    dt_ms: float = 0.025,
    n_record_sites: int = 11,
    record_imem: bool = False,
) -> PassiveCylinderResult:
    """Simulate a passive cylinder with current injection at x=0, sealed at x=L.

    Returns V (relative to E_pas) at evenly spaced sites along the cylinder.

    Defaults are chosen so τ_m = R_m·C_m = 10 ms and the simulation runs long
    enough to reach steady state for a comparison against the analytic
    closed-form solution.
    """
    from neuron import h

    h.load_file("stdrun.hoc")

    sec = h.Section(name="cyl")
    sec.L = L_um
    sec.diam = d_um
    sec.nseg = nseg
    sec.Ra = Ra_ohm_cm
    sec.cm = Cm_uF_cm2
    sec.insert("pas")
    for seg in sec:
        seg.pas.g = 1.0 / Rm_ohm_cm2
        seg.pas.e = e_pas_mV

    # Place the cable along z from -L/2 to +L/2 so the per-segment endpoint
    # coords used for line-source V_e match the FEM mesh convention.
    h.pt3dclear(sec=sec)
    h.pt3dadd(0.0, 0.0, -L_um / 2.0, d_um, sec=sec)
    h.pt3dadd(0.0, 0.0, +L_um / 2.0, d_um, sec=sec)

    iclamp = h.IClamp(sec(0.0))
    iclamp.delay = t_inj_start_ms
    iclamp.dur = t_inj_end_ms - t_inj_start_ms
    iclamp.amp = I0_nA

    xs_norm = np.linspace(0.0, 1.0, n_record_sites)
    x_um = xs_norm * L_um
    t_vec = h.Vector().record(h._ref_t)
    v_vecs = [h.Vector().record(sec(float(x))._ref_v) for x in xs_norm]

    imem_rec = None
    imem_handles = None
    if record_imem:
        from fem_neuron._validation.line_source import (
            record_neuron_segment_imem,
        )
        imem_rec, imem_handles = record_neuron_segment_imem([sec])

    h.dt = dt_ms
    h.finitialize(e_pas_mV)
    h.continuerun(t_stop_ms)

    t = np.asarray(t_vec.to_python())
    v = np.array([vec.to_python() for vec in v_vecs])
    v_rel = v - e_pas_mV

    if record_imem:
        from fem_neuron._validation.line_source import finalize_neuron_recording
        imem_rec = finalize_neuron_recording(imem_rec, imem_handles, t_vec)

    return PassiveCylinderResult(
        t_ms=t,
        v_mV=v_rel,
        x_um=x_um,
        v_steady_mV=v_rel[:, -1].copy(),
        imem_recording=imem_rec,
    )
