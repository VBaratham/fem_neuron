"""Run a scenario through both NEURON and fem_neuron, then overlay V_m and V_e.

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
        return {"t_ms":     np.ndarray,             # (n_t,)
                "v_mV":     np.ndarray,             # (n_t,)
                "v_e_uV":   np.ndarray,             # (n_t, n_probes)
                "probes_um": np.ndarray}            # (n_probes, 3)

The runner imports the scenario, calls ``run(h)`` once with NEURON's h
and once with fem_neuron's h, and overlays:

  - V_m (top)
  - V_e(t) at the *nearest* probe (cell-radial-distance-wise)
  - V_e(t) at the *farthest* probe
  - V_e(r) snapshot at end-of-run, with all probes sorted by radial dist

Usage::

    python comparisons/runner.py passive_cylinder
    python comparisons/runner.py hh_single --replot   # just re-plot from saved npz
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


def _radial_distance_um(probes_um: np.ndarray) -> np.ndarray:
    """Return cell-radial distance for each probe.

    Assumes the cell is centred near the origin and oriented roughly
    along z; we use the xy-projected magnitude. Good enough for the
    single-section demos where pt3d is along z, and adequate for M&S
    j7 if the IClamp's soma sits near (0,0,0) in the HOC frame.
    """
    p = np.asarray(probes_um, dtype=np.float64)
    return np.linalg.norm(p[:, :2], axis=1)


def _plot_overlay(
    scenario_dir: Path,
    meta: dict,
    t_n, v_n, v_e_n, w_n,
    t_f, v_f, v_e_f, w_f,
    probes_um,
    out_name: str = "overlay.png",
):
    radii = _radial_distance_um(probes_um)
    order = np.argsort(radii)
    # By default the V_e(t) panels show the nearest and farthest probes.
    # Scenarios can override via META["v_e_t_radii_um"] = (r_near, r_far)
    # to pin the panels to specific radii — useful when extending the
    # probe set out into the LSA-converged far field while keeping the
    # canonical near and mid probes on display.
    v_e_t_radii = meta.get("v_e_t_radii_um")
    if v_e_t_radii is not None:
        near_idx = int(np.argmin(np.abs(radii - float(v_e_t_radii[0]))))
        far_idx = int(np.argmin(np.abs(radii - float(v_e_t_radii[1]))))
    else:
        near_idx = int(order[0])
        far_idx = int(order[-1])
    # Pick a snapshot time for V_e(r) that captures the most informative
    # state: the time when V_e_NEURON + V_e_FEM at the near probe is
    # maximum-positive within a window starting 1 ms after stim onset.
    # For AP scenarios this picks the Na-sink (rising-edge) phase of
    # the dipole, where V_e is positive at the near probe and decays
    # monotonically with r — the intuitive radial-decay shape. The
    # K-source phase has equal-magnitude opposite-sign V_e but plotting
    # negative-decreasing-with-r is harder to read.
    # Same t for both backends so they're comparable on the same panel.
    t_common = t_n if len(t_n) <= len(t_f) else t_f
    v_e_n_near = np.interp(t_common, t_n, v_e_n[:, near_idx])
    v_e_f_near = np.interp(t_common, t_f, v_e_f[:, near_idx])
    # Skip the very first dt after stim turn-on (one-timestep capacitive
    # ringing on passive_cylinder dominates an unfiltered argmax). 0.1 ms
    # is enough to clear that without losing the AP wavefront on
    # hh_cable (peak at t≈stim_t_ms + 0.8 ms).
    t_min_ms = (
        float(meta["stim_t_ms"]) + 0.1
        if meta.get("stim_t_ms") is not None
        else 0.1
    )
    mask = t_common >= t_min_ms
    if mask.any():
        sub = np.where(mask)[0]
        scores = v_e_n_near[sub] + v_e_f_near[sub]
        t_snap_ms = float(t_common[sub[int(np.argmax(scores))]])
    else:
        t_snap_ms = float(t_common[-1])
    t_snap_idx_n = int(np.argmin(np.abs(t_n - t_snap_ms)))
    t_snap_idx_f = int(np.argmin(np.abs(t_f - t_snap_ms)))

    # Layout: thin stimulus panel on top, V_m below (full width), then
    # V_e(t) near + far side-by-side, then V_e(r) full-width on the
    # bottom.
    fig = plt.figure(figsize=(11, 11.5))
    gs = fig.add_gridspec(
        4, 2, height_ratios=[0.8, 3, 2, 2], hspace=0.30, wspace=0.25,
    )
    ax_stim = fig.add_subplot(gs[0, :])
    ax_vm = fig.add_subplot(gs[1, :], sharex=ax_stim)
    ax_near = fig.add_subplot(gs[2, 0], sharex=ax_stim)
    ax_far = fig.add_subplot(gs[2, 1], sharex=ax_stim)
    ax_radial = fig.add_subplot(gs[3, :])

    # --- Stimulus (thin panel on top, hides from V_m's x axis) ---
    stim_t_ms = meta.get("stim_t_ms")
    stim_amp_nA = meta.get("stim_amp_nA")
    stim_dur_ms = meta.get("stim_dur_ms")
    t_max = float(max(t_n[-1], t_f[-1]))
    if stim_t_ms is not None and stim_amp_nA is not None:
        stim_off_ms = min(
            t_max,
            stim_t_ms + stim_dur_ms if stim_dur_ms is not None else t_max,
        )
        # Build a step function over [0, t_max] that's 0 outside
        # [stim_t_ms, stim_off_ms] and stim_amp_nA inside.
        if stim_off_ms >= t_max:
            t_edge = np.array(
                [0.0, stim_t_ms, stim_t_ms, t_max]
            )
            i_edge = np.array(
                [0.0, 0.0, stim_amp_nA, stim_amp_nA]
            )
        else:
            t_edge = np.array(
                [0.0, stim_t_ms, stim_t_ms, stim_off_ms, stim_off_ms, t_max]
            )
            i_edge = np.array(
                [0.0, 0.0, stim_amp_nA, stim_amp_nA, 0.0, 0.0]
            )
        ax_stim.plot(t_edge, i_edge, color="k", lw=1.4)
        ax_stim.set_ylim(
            min(0.0, stim_amp_nA) - 0.1 * abs(stim_amp_nA) - 1e-3,
            max(0.0, stim_amp_nA) + 0.2 * abs(stim_amp_nA) + 1e-3,
        )
    ax_stim.set_ylabel("I_clamp\n(nA)", fontsize=9)
    ax_stim.tick_params(labelbottom=False)
    ax_stim.grid(alpha=0.3)

    # --- V_m ---
    ax_vm.plot(t_n, v_n, lw=1.5,
               label=f"NEURON (cable equation, {_fmt_wall(w_n)})", color="C0")
    ax_vm.plot(t_f, v_f, lw=1.5,
               label=f"fem_neuron (KNP-EMI 3D FEM, {_fmt_wall(w_f)})",
               color="C3", linestyle="--")
    ax_vm.set_xlabel("t (ms)")
    ax_vm.set_ylabel(f"V_m at {meta['site']} (mV)")
    ax_vm.set_title(meta["title"])
    ax_vm.legend(loc="best", fontsize=9)
    ax_vm.grid(alpha=0.3)

    # --- V_e(t) at near and far probes ---
    _plot_v_e_t(ax_near, t_n, v_e_n[:, near_idx], t_f, v_e_f[:, near_idx],
                radii[near_idx], probes_um[near_idx])
    _plot_v_e_t(ax_far, t_n, v_e_n[:, far_idx], t_f, v_e_f[:, far_idx],
                radii[far_idx], probes_um[far_idx])
    ax_near.set_xlabel("t (ms)")
    ax_far.set_xlabel("t (ms)")
    # Shared y-axis on the V_e(t) panels so the near-vs-far amplitude
    # difference is read off the geometry, not the scale.
    y_min = float(min(v_e_n[:, [near_idx, far_idx]].min(),
                      v_e_f[:, [near_idx, far_idx]].min()))
    y_max = float(max(v_e_n[:, [near_idx, far_idx]].max(),
                      v_e_f[:, [near_idx, far_idx]].max()))
    margin = 0.05 * (y_max - y_min) if y_max > y_min else 1.0
    ax_near.set_ylim(y_min - margin, y_max + margin)
    ax_far.set_ylim(y_min - margin, y_max + margin)

    # --- V_e(r) snapshot at peak-dipole time (same t for both) ---
    r_sorted = radii[order]
    v_e_n_snap = v_e_n[t_snap_idx_n, order]
    v_e_f_snap = v_e_f[t_snap_idx_f, order]
    ax_radial.plot(r_sorted, v_e_n_snap, marker="o", lw=1.5, color="C0",
                   label="NEURON (LSA)")
    ax_radial.plot(r_sorted, v_e_f_snap, marker="s", lw=1.5, color="C3",
                   linestyle="--", label="fem_neuron")
    ax_radial.set_xscale("log")
    ax_radial.set_xlabel("radial distance from cell axis (µm)")
    ax_radial.set_ylabel(f"V_e at t = {t_snap_ms:g} ms (µV)")
    ax_radial.legend(loc="best", fontsize=9)
    ax_radial.grid(alpha=0.3, which="both")

    out = scenario_dir / out_name
    plt.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


def _plot_v_e_t(ax, t_n, v_e_n_one, t_f, v_e_f_one, r_um, xyz_um):
    label_loc = f"r={r_um:.1f} µm  ({xyz_um[0]:.0f}, {xyz_um[1]:.0f}, {xyz_um[2]:.0f}) µm"
    ax.plot(t_n, v_e_n_one, lw=1.4, color="C0",
            label=f"NEURON LSA")
    ax.plot(t_f, v_e_f_one, lw=1.4, color="C3", linestyle="--",
            label=f"fem_neuron")
    ax.set_ylabel(f"V_e (µV)\n{label_loc}", fontsize=9)
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)


def _names(tag: str | None) -> tuple[str, str, str]:
    """(NEURON trace, FEM trace, overlay) file names for an optional run tag."""
    if not tag:
        return "trace_neuron.npz", "trace_fem.npz", "overlay.png"
    return f"trace_neuron.{tag}.npz", f"trace_fem.{tag}.npz", f"overlay.{tag}.png"


def _replot(scenario_dir: Path, meta: dict, tag: str | None = None) -> None:
    neuron_name, fem_name, overlay_name = _names(tag)
    n = np.load(scenario_dir / neuron_name)
    f = np.load(scenario_dir / fem_name)
    if "probes_um" in n.files:
        probes_um = n["probes_um"]
    elif "probes_um" in f.files:
        probes_um = f["probes_um"]
    else:
        # Old npz from before probe positions were saved — fall back to
        # the scenario module's PROBES_UM constant. If the scenario has
        # since been updated to use a different probe count, trim to
        # whatever the npz actually has.
        scen = _load(scenario_dir)
        probes_um = np.asarray(scen.PROBES_UM, dtype=np.float64)
        n_recorded = n["v_e_uV"].shape[1]
        if probes_um.shape[0] != n_recorded:
            probes_um = probes_um[:n_recorded]
    _plot_overlay(
        scenario_dir, meta,
        t_n=n["t_ms"], v_n=n["v_mV"], v_e_n=n["v_e_uV"], w_n=float(n["wall_s"]),
        t_f=f["t_ms"], v_f=f["v_mV"], v_e_f=f["v_e_uV"], w_f=float(f["wall_s"]),
        probes_um=probes_um, out_name=overlay_name,
    )
    v_n, v_f = n["v_mV"], f["v_mV"]
    print(f"V_m at t=tstop: NEURON {v_n[-1]:.3f} mV, FEM {v_f[-1]:.3f} mV "
          f"(Δ {v_f[-1]-v_n[-1]:+.3f} mV)")


def main(scenario_name: str, replot: bool = False, neuron_only: bool = False,
         tag: str | None = None) -> None:
    import os

    neuron_name, fem_name, overlay_name = _names(tag)

    scenario_dir = (HERE / scenario_name).resolve()
    if not (scenario_dir / "scenario.py").is_file():
        sys.exit(f"missing {scenario_dir/'scenario.py'}")
    scen = _load(scenario_dir)
    meta = scen.META

    if replot:
        _replot(scenario_dir, meta, tag)
        return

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
    from neuron import h as h_n
    n_out, w_n = _time("NEURON", lambda: scen.run(h_n))
    t_n, v_n, v_e_n = n_out["t_ms"], n_out["v_mV"], n_out["v_e_uV"]
    probes_um = np.asarray(n_out["probes_um"], dtype=np.float64)

    if neuron_only:
        # Save NEURON-only trace and exit before paying for the FEM pass.
        # Used by fit_ms.py to compute the eFEL target without running
        # the (~25 min) FEM simulation.
        n_extras_only = {}
        _CANONICAL_NO = {"t_ms", "v_mV", "v_e_uV", "probes_um"}
        for k, v in n_out.items():
            if k in _CANONICAL_NO or v is None:
                continue
            try:
                n_extras_only[k] = np.asarray(v)
            except (TypeError, ValueError):
                pass
        np.savez(scenario_dir / neuron_name,
                 t_ms=t_n, v_mV=v_n, v_e_uV=v_e_n,
                 probes_um=probes_um, wall_s=w_n, **n_extras_only)
        print(f"NEURON-only run complete. V_m at tstop: {v_n[-1]:.3f} mV")
        return

    # --- fem_neuron -----------------------------------------------------
    from fem_neuron import h as h_f
    from fem_neuron.config import config as fem_cfg
    with fem_cfg.override(meta.get("fem_config")):
        f_out, w_f = _time("fem_neuron", lambda: scen.run(h_f))
    t_f, v_f, v_e_f = f_out["t_ms"], f_out["v_mV"], f_out["v_e_uV"]

    # Save any scenario-supplied fields beyond the canonical (t, v, v_e,
    # probes) set. Diagnostics-friendly: scenarios can return per-segment
    # V_m, NEURON channel/gate vectors, FEM-side codegen state, etc.,
    # without the runner having to know the names in advance.
    _CANONICAL = {"t_ms", "v_mV", "v_e_uV", "probes_um"}

    def _extras(out: dict) -> dict:
        ext: dict = {}
        for k, v in out.items():
            if k in _CANONICAL or v is None:
                continue
            try:
                ext[k] = np.asarray(v)
            except (TypeError, ValueError):
                pass  # non-numpy-able value; skip
        return ext

    n_extras = _extras(n_out)
    f_extras = _extras(f_out)
    np.savez(scenario_dir / neuron_name,
             t_ms=t_n, v_mV=v_n, v_e_uV=v_e_n,
             probes_um=probes_um, wall_s=w_n, **n_extras)
    np.savez(scenario_dir / fem_name,
             t_ms=t_f, v_mV=v_f, v_e_uV=v_e_f,
             probes_um=probes_um, wall_s=w_f, **f_extras)

    _plot_overlay(
        scenario_dir, meta,
        t_n=t_n, v_n=v_n, v_e_n=v_e_n, w_n=w_n,
        t_f=t_f, v_f=v_f, v_e_f=v_e_f, w_f=w_f,
        probes_um=probes_um, out_name=overlay_name,
    )
    print(f"V_m at t=tstop: NEURON {v_n[-1]:.3f} mV, FEM {v_f[-1]:.3f} mV "
          f"(Δ {v_f[-1]-v_n[-1]:+.3f} mV)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario", help="scenario directory name")
    parser.add_argument("--replot", action="store_true",
                        help="Skip the simulation; just regenerate "
                             "overlay.png from existing trace_*.npz files")
    parser.add_argument("--neuron-only", action="store_true",
                        help="Run only the NEURON side; skip the FEM "
                             "simulation. Used by fit_ms.py to compute "
                             "the target trace without paying for a full "
                             "FEM pass.")
    parser.add_argument("--tag",
                        help="Write trace_{neuron,fem}.<tag>.npz / overlay.<tag>.png "
                             "instead of the default names, to keep variant "
                             "runs (e.g. solver settings) side by side.")
    args = parser.parse_args()
    main(args.scenario, replot=args.replot, neuron_only=args.neuron_only, tag=args.tag)
