"""Run a scenario through both NEURON and fem_neuron, then overlay V_m.

Each scenario is a Python module ``scenario.py`` inside its own directory
under ``comparisons/``. The module exposes:

    META = {
        "title":      str,    # plot title
        "site":       str,    # human label for the recording point
        "stim_t_ms":  float,  # OPTIONAL — marker drawn on the overlay
        "fem_config": dict,   # OPTIONAL — applied to fem_neuron.config
                              # before the FEM run only, e.g.
                              # {"solver": {"direct_solver": True}}
    }

    def run(h) -> dict:
        # build sections / mechanisms / IClamps using the supplied h,
        # set h.tstop / h.dt / h.celsius, call h.finitialize and
        # h.continuerun, then extract the recorded vectors into numpy
        # arrays and return:
        return {"t_ms": np.ndarray, "v_mV": np.ndarray}

The runner imports the scenario, calls ``run(h)`` once with NEURON's h
and once with fem_neuron's h, and overlays the two traces.

Usage::

    python comparisons/runner.py passive_cylinder
    python comparisons/runner.py hh_single
"""
from __future__ import annotations
import argparse, importlib.util, sys, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Loading scenario.py via importlib otherwise drops a __pycache__ next to
# each scenario; the runner imports them as throwaway modules so caching
# the bytecode is wasted clutter.
sys.dont_write_bytecode = True

HERE = Path(__file__).parent


def _load(scenario_dir: Path):
    spec = importlib.util.spec_from_file_location(
        f"_cmp_{scenario_dir.name}", scenario_dir / "scenario.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _time(label: str, fn):
    t0 = time.time()
    out = fn()
    elapsed = time.time() - t0
    print(f"{label} wall: {elapsed:.2f}s")
    return out, elapsed


def main(scenario_name: str) -> None:
    scenario_dir = (HERE / scenario_name).resolve()
    if not (scenario_dir / "scenario.py").is_file():
        sys.exit(f"missing {scenario_dir/'scenario.py'}")
    scen = _load(scenario_dir)
    meta = scen.META

    # --- NEURON ---------------------------------------------------------
    from neuron import h as h_n
    h_n.load_file("stdrun.hoc")
    n_out, w_n = _time("NEURON", lambda: scen.run(h_n))
    t_n, v_n = n_out["t_ms"], n_out["v_mV"]

    # --- fem_neuron -----------------------------------------------------
    from fem_neuron import h as h_f
    from fem_neuron.config import config as fem_cfg
    with fem_cfg.override(meta.get("fem_config")):
        f_out, w_f = _time("fem_neuron", lambda: scen.run(h_f))
    t_f, v_f = f_out["t_ms"], f_out["v_mV"]

    np.savez(scenario_dir / "trace_neuron.npz", t_ms=t_n, v_mV=v_n, wall_s=w_n)
    np.savez(scenario_dir / "trace_fem.npz", t_ms=t_f, v_mV=v_f, wall_s=w_f)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t_n, v_n, lw=1.5,
            label=f"NEURON (cable equation, {w_n:.2f}s)", color="C0")
    ax.plot(t_f, v_f, lw=1.5,
            label=f"fem_neuron (KNP-EMI 3D FEM, {w_f:.2f}s)",
            color="C3", linestyle="--")
    if meta.get("stim_t_ms") is not None:
        ax.axvline(float(meta["stim_t_ms"]), color="k", ls=":", lw=0.5,
                   alpha=0.6,
                   label=f"IClamp on (t={float(meta['stim_t_ms']):g} ms)")
    ax.set_xlabel("t (ms)")
    ax.set_ylabel(f"V_m at {meta['site']} (mV)")
    ax.set_title(meta["title"])
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    out = scenario_dir / "overlay.png"
    plt.savefig(out, dpi=140)
    print(f"saved {out}")
    print(f"V_m at t=tstop: NEURON {v_n[-1]:.3f} mV, FEM {v_f[-1]:.3f} mV "
          f"(Δ {v_f[-1]-v_n[-1]:+.3f} mV)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario", help="scenario directory name")
    args = parser.parse_args()
    main(args.scenario)
