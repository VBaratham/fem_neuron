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
    print(f"{label} wall: {_fmt_wall(elapsed)}")
    return out, elapsed


def _fmt_wall(s: float) -> str:
    """Pick a unit so the wall time is nonzero at 2 decimals."""
    if s >= 1.0:
        return f"{s:.2f}s"
    if s >= 1e-3:
        return f"{s * 1e3:.2f}ms"
    return f"{s * 1e6:.2f}µs"


def main(scenario_name: str) -> None:
    import os

    scenario_dir = (HERE / scenario_name).resolve()
    if not (scenario_dir / "scenario.py").is_file():
        sys.exit(f"missing {scenario_dir/'scenario.py'}")
    scen = _load(scenario_dir)
    meta = scen.META

    # NEURON's HOC path resolution latches the cwd that's active at
    # ``from neuron import h`` time. If the scenario needs to load HOC
    # files from a particular directory (e.g. M&S 1996's ``demofig1.hoc``,
    # which calls ``xopen("cells/j7.hoc")`` relative to its own location),
    # it can declare a ``WORKING_DIR`` module-level attribute and we'll
    # chdir into it before importing ``neuron``.
    working_dir = getattr(scen, "WORKING_DIR", None)
    if working_dir is not None:
        os.chdir(working_dir)
        # The scenario module's `from fem_neuron.recording import record_v_e`
        # triggered fem_neuron's __init__ — which runs `discover_default()`
        # at import time, in the project root, finding nothing. Re-run it
        # now that we're in the actual cells dir so the codegen-generated
        # mechanisms in ``./_fem_neuron_generated/`` get picked up.
        from fem_neuron import h as _h_for_discovery
        _h_for_discovery._mech_registry.discover_default()
        _h_for_discovery._neuron_dlls = list(
            _h_for_discovery._mech_registry.discover_neuron_libs_default()
        )

    # --- NEURON ---------------------------------------------------------
    # NB: scenarios load whatever they need themselves (stdrun.hoc for the
    # synthetic cells, nrngui.hoc for HOC-driven ones). The runner used to
    # preload stdrun, but that breaks any scenario whose own wrapper loads
    # nrngui — NEURON's run-control state collides.
    from neuron import h as h_n
    n_out, w_n = _time("NEURON", lambda: scen.run(h_n))
    t_n, v_n = n_out["t_ms"], n_out["v_mV"]

    # --- fem_neuron -----------------------------------------------------
    from fem_neuron import h as h_f
    from fem_neuron.config import config as fem_cfg
    with fem_cfg.override(meta.get("fem_config")):
        f_out, w_f = _time("fem_neuron", lambda: scen.run(h_f))
    t_f, v_f = f_out["t_ms"], f_out["v_mV"]

    v_e_n = n_out["v_e_uV"]
    v_e_f = f_out["v_e_uV"]
    np.savez(scenario_dir / "trace_neuron.npz",
             t_ms=t_n, v_mV=v_n, v_e_uV=v_e_n, wall_s=w_n)
    np.savez(scenario_dir / "trace_fem.npz",
             t_ms=t_f, v_mV=v_f, v_e_uV=v_e_f, wall_s=w_f)

    fig, (ax, ax_e) = plt.subplots(
        2, 1, figsize=(9, 8), sharex=True,
        gridspec_kw={"height_ratios": [3, 2]},
    )

    ax.plot(t_n, v_n, lw=1.5,
            label=f"NEURON (cable equation, {_fmt_wall(w_n)})", color="C0")
    ax.plot(t_f, v_f, lw=1.5,
            label=f"fem_neuron (KNP-EMI 3D FEM, {_fmt_wall(w_f)})",
            color="C3", linestyle="--")
    if meta.get("stim_t_ms") is not None:
        ax.axvline(float(meta["stim_t_ms"]), color="k", ls=":", lw=0.5,
                   alpha=0.6,
                   label=f"IClamp on (t={float(meta['stim_t_ms']):g} ms)")
    ax.set_ylabel(f"V_m at {meta['site']} (mV)")
    ax.set_title(meta["title"])
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)

    labels = meta.get("probe_labels") or [
        f"probe {i}" for i in range(v_e_n.shape[1])
    ]
    cmap_n = plt.cm.Blues(np.linspace(0.5, 0.9, v_e_n.shape[1]))
    cmap_f = plt.cm.Reds(np.linspace(0.5, 0.9, v_e_f.shape[1]))
    for j, lab in enumerate(labels):
        ax_e.plot(t_n, v_e_n[:, j], lw=1.4, color=cmap_n[j],
                  label=f"NEURON LSA — {lab}")
        ax_e.plot(t_f, v_e_f[:, j], lw=1.4, color=cmap_f[j],
                  linestyle="--",
                  label=f"fem_neuron — {lab}")
    if meta.get("stim_t_ms") is not None:
        ax_e.axvline(float(meta["stim_t_ms"]), color="k", ls=":",
                     lw=0.5, alpha=0.6)
    ax_e.set_ylabel("V_e (µV)")
    ax_e.set_xlabel("t (ms)")
    ax_e.legend(loc="best", fontsize=8)
    ax_e.grid(alpha=0.3)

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
