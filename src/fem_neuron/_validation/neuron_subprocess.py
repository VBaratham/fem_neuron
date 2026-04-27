"""Run NEURON in a separate subprocess so MPI-launched FEM drivers
don't deadlock on `from neuron import h`.

NEURON detects MPI environment variables at import time and tries to
init its own MPI bindings, which conflicts with the mpi4py + dolfinx
+ cgx MPI lifecycle already established by the FEM ranks. The fix is
to never import NEURON in an mpiexec'd process — instead, rank 0
invokes a clean Python subprocess that runs NEURON and writes its
results to disk, then the FEM ranks read the file.

Usage from a driver:
    from fem_neuron._validation.neuron_subprocess import (
        run_neuron_y_junction_subprocess,
    )
    neu = run_neuron_y_junction_subprocess(
        L_um=200.0, diam_um=4.0, t_stop_ms=50.0, dt_ms=0.5,
        I_inj_nA=0.5,
    )

This module also serves as a CLI when run with `python -m`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


# -----------------------------------------------------------------------------
# Public driver — callable from rank 0 of an MPI-launched process.
# -----------------------------------------------------------------------------


def run_neuron_y_junction_subprocess(
    *,
    L_um: float = 200.0,
    diam_um: float = 4.0,
    Rm_ohm_cm2: float = 10_000.0,
    Cm_uF_cm2: float = 1.0,
    Ra_ohm_cm: float = 100.0,
    e_leak_mV: float = -70.0,
    v_init_mV: float = -70.0,
    t_stop_ms: float = 50.0,
    dt_ms: float = 0.5,
    I_inj_nA: float = 0.5,
    nseg: int = 21,
) -> dict:
    """Spawn a clean Python subprocess to run NEURON for a Y-junction.

    Returns a dict with the V_m traces at the six standard sample
    positions: parent(0), parent(1), ch1(0.5), ch2(0.5), ch1(1), ch2(1).
    """
    config = {
        "kind": "y_junction",
        "L_um": L_um, "diam_um": diam_um,
        "Rm_ohm_cm2": Rm_ohm_cm2, "Cm_uF_cm2": Cm_uF_cm2, "Ra_ohm_cm": Ra_ohm_cm,
        "e_leak_mV": e_leak_mV, "v_init_mV": v_init_mV,
        "t_stop_ms": t_stop_ms, "dt_ms": dt_ms,
        "I_inj_nA": I_inj_nA, "nseg": nseg,
    }
    return _run_subprocess(config)


# -----------------------------------------------------------------------------
# Subprocess plumbing.
# -----------------------------------------------------------------------------


def _run_subprocess(config: dict) -> dict:
    """Invoke this module as a script in a clean MPI-free environment."""
    with tempfile.TemporaryDirectory(prefix="neuron_sub_") as tmp:
        tmp_path = Path(tmp)
        config_path = tmp_path / "config.json"
        out_path = tmp_path / "result.npz"
        config_path.write_text(json.dumps(config))

        # Strip MPI env vars so NEURON doesn't try to init its own MPI.
        # Keep PATH, PYTHONPATH, conda env vars.
        env = {
            k: v for k, v in os.environ.items()
            if not k.startswith(("OMPI_", "MPICH_", "PMI_", "HYDRA_",
                                  "MPI_", "I_MPI_", "MV2_"))
        }
        # mpiexec sets these to identify the rank — must clear so NEURON
        # doesn't think it's rank 0 of an MPI world.
        for k in ("PMIX_RANK", "PMIX_NSPACE", "PMIX_SERVER_URI3",
                  "PMIX_GDS_MODULE", "OMPI_COMM_WORLD_RANK",
                  "OMPI_COMM_WORLD_SIZE", "OMPI_UNIVERSE_SIZE"):
            env.pop(k, None)

        cmd = [
            sys.executable, "-u", "-m",
            "fem_neuron._validation.neuron_subprocess",
            "--config", str(config_path), "--output", str(out_path),
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"NEURON subprocess failed (exit {res.returncode}):\n"
                f"--- stdout ---\n{res.stdout}\n--- stderr ---\n{res.stderr}"
            )
        if not out_path.exists():
            raise RuntimeError(
                f"NEURON subprocess finished but didn't produce {out_path}.\n"
                f"--- stdout tail ---\n{res.stdout[-2000:]}"
            )
        with np.load(out_path) as data:
            return {k: data[k].copy() for k in data.files}


# -----------------------------------------------------------------------------
# Entry point — runs in the *clean* subprocess, so importing NEURON is OK.
# -----------------------------------------------------------------------------


def _y_junction_neuron(config: dict) -> dict:
    """Inside the clean subprocess: run NEURON Y-junction sim."""
    from neuron import h
    h.load_file("stdrun.hoc")

    L = config["L_um"]
    d = config["diam_um"]
    nseg = int(config["nseg"])
    Ra = config["Ra_ohm_cm"]
    Cm = config["Cm_uF_cm2"]
    e_leak = config["e_leak_mV"]
    g_leak = 1.0 / config["Rm_ohm_cm2"]   # S/cm²
    v_init = config["v_init_mV"]
    t_stop = config["t_stop_ms"]
    dt = config["dt_ms"]
    I_inj = config["I_inj_nA"]

    p = h.Section(name="parent")
    p.L = L; p.diam = d; p.Ra = Ra; p.cm = Cm; p.nseg = nseg
    ch1 = h.Section(name="ch1"); ch1.L = L; ch1.diam = d
    ch1.Ra = Ra; ch1.cm = Cm; ch1.nseg = nseg
    ch2 = h.Section(name="ch2"); ch2.L = L; ch2.diam = d
    ch2.Ra = Ra; ch2.cm = Cm; ch2.nseg = nseg
    ch1.connect(p, 1.0, 0.0)
    ch2.connect(p, 1.0, 0.0)
    for s in (p, ch1, ch2):
        s.insert("pas")
        for seg in s:
            seg.pas.g = g_leak
            seg.pas.e = e_leak
    h.pt3dclear(sec=p); h.pt3dadd(0.0, 0.0, 0.0, d, sec=p)
    h.pt3dadd(0.0, 0.0, L, d, sec=p)
    h.pt3dclear(sec=ch1); h.pt3dadd(0.0, 0.0, L, d, sec=ch1)
    h.pt3dadd(L, 0.0, L, d, sec=ch1)
    h.pt3dclear(sec=ch2); h.pt3dadd(0.0, 0.0, L, d, sec=ch2)
    h.pt3dadd(-L, 0.0, L, d, sec=ch2)

    iclamp = h.IClamp(p(0.0))
    iclamp.delay = 0.0; iclamp.dur = t_stop; iclamp.amp = I_inj
    v_inj   = h.Vector().record(p(0.0)._ref_v)
    v_branch= h.Vector().record(p(1.0)._ref_v)
    v_mid1  = h.Vector().record(ch1(0.5)._ref_v)
    v_mid2  = h.Vector().record(ch2(0.5)._ref_v)
    v_tip1  = h.Vector().record(ch1(1.0)._ref_v)
    v_tip2  = h.Vector().record(ch2(1.0)._ref_v)
    t_vec   = h.Vector().record(h._ref_t)

    from fem_neuron._validation.line_source import (
        record_neuron_segment_imem, finalize_neuron_recording,
    )
    imem_rec, imem_handles = record_neuron_segment_imem([p, ch1, ch2])

    h.dt = dt
    h.finitialize(v_init)
    h.continuerun(t_stop)

    imem = finalize_neuron_recording(imem_rec, imem_handles, t_vec)

    return {
        "t_ms":       np.asarray(t_vec.to_python()),
        "v_inj":      np.asarray(v_inj.to_python()),
        "v_branch":   np.asarray(v_branch.to_python()),
        "v_mid1":     np.asarray(v_mid1.to_python()),
        "v_mid2":     np.asarray(v_mid2.to_python()),
        "v_tip1":     np.asarray(v_tip1.to_python()),
        "v_tip2":     np.asarray(v_tip2.to_python()),
        # i_mem traces, packed for npz round-trip
        "imem_t_ms":  imem.t_ms,
        "imem_st":    imem.imem_st,
        "imem_p1_um": imem.p1_um,
        "imem_p2_um": imem.p2_um,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    kind = config["kind"]
    if kind == "y_junction":
        out = _y_junction_neuron(config)
    else:
        raise ValueError(f"Unknown kind: {kind!r}")
    np.savez(args.output, **out)
    print(f"NEURON subprocess: wrote {len(out)} arrays to {args.output}",
          flush=True)


if __name__ == "__main__":
    main()
