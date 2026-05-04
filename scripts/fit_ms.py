"""Tier-2 multi-parameter fit of M&S j7 to NEURON-target firing.

Bayesian optimization over 5 axon-region scales:
    axon_gnabar_scale, axon_gkv_scale, axon_gpas_scale, axon_cm_scale,
    global_gnabar_scale.

The fit script writes ``/tmp/ms_fit_params.json`` before each runner
invocation; ``comparisons/ms_j7/scenario.py`` reads it and applies the
scales ONLY on the FEM side (NEURON sees vanilla M&S so the target
remains paper-faithful).

Loss is two-regime:
    not firing:    L = max(0, target_peak − V_peak)        [smooth]
    firing:        weighted eFEL features                  [shape]

Run via::

    conda run -n fem_neuron-env python scripts/fit_ms.py
"""
from __future__ import annotations
import json
import os
import subprocess
import time
from pathlib import Path
import numpy as np
import efel
from skopt import gp_minimize
from skopt.space import Real
from skopt.utils import use_named_args

PROJECT = Path(__file__).resolve().parents[1]
TRACE_DIR = PROJECT / "comparisons/ms_j7"
PARAM_FILE = Path("/tmp/ms_fit_params.json")
LOG_FILE = Path("/tmp/ms_fit.log")
STATE_FILE = Path("/tmp/ms_fit_state.json")  # structured resumable state

# Stim window (must match scenario.py); fast-mode tstop=8 ms
STIM_START_MS = 1.0
STIM_END_MS = 6.0  # stim ends 5 ms after onset (st.dur=5 in scenario)
TSTOP_MS = 8.0     # fast-mode value


def compute_features(t_ms: np.ndarray, vm_mV: np.ndarray) -> dict:
    """Return eFEL features for an AP trace."""
    trace = {
        "T": t_ms,
        "V": vm_mV,
        "stim_start": [STIM_START_MS],
        "stim_end": [STIM_END_MS],
    }
    feature_names = [
        "Spikecount",
        "AP_height",
        "AP_amplitude",
        "time_to_first_spike",
        "AHP_depth_abs",
        "AP_width",
    ]
    out = efel.getFeatureValues([trace], feature_names)[0]
    return out


def neuron_target_features() -> dict:
    """Compute target features from the saved NEURON trace.

    Run a baseline FEM scenario invocation first (with scales=1 and
    _fast_mode=True) so trace_neuron.npz is at the same tstop=8 ms
    sim window the BO loop will use. eFEL features that depend on AHP
    or AP_width need the post-AP region, so a 5 ms-only NEURON trace
    would give partially-defined targets.
    """
    print("Running NEURON baseline at tstop=8 ms for target features...")
    baseline = {
        "_fast_mode": True,
        "axon_gnabar_scale": 1.0,
        "axon_gkv_scale": 1.0,
        "axon_gpas_scale": 1.0,
        "axon_cm_scale": 1.0,
        "global_gnabar_scale": 1.0,
    }
    PARAM_FILE.write_text(json.dumps(baseline))
    cmd = [
        "conda", "run", "--no-capture-output", "-n", "fem_neuron-env",
        "python", "-u", "comparisons/runner.py", "ms_j7", "--neuron-only",
    ]
    res = subprocess.run(cmd, cwd=str(PROJECT), capture_output=True, text=True,
                         timeout=600)
    if res.returncode != 0:
        print(res.stderr[-1500:])
        raise RuntimeError("baseline run failed")
    n = np.load(TRACE_DIR / "trace_neuron.npz")
    return compute_features(n["t_ms"], n["v_mV"])


def run_fem(params: dict) -> tuple[np.ndarray, np.ndarray] | None:
    """Run the FEM side of the runner with given params; return (t, V_m
    at iseg) or None on failure. Writes /tmp/ms_fit_params.json so
    scenario.py picks them up. Always uses _fast_mode=True."""
    full = dict(params)
    full["_fast_mode"] = True
    PARAM_FILE.write_text(json.dumps(full))
    cmd = [
        "conda", "run", "--no-capture-output", "-n", "fem_neuron-env",
        "python", "-u", "comparisons/runner.py", "ms_j7",
    ]
    res = subprocess.run(
        cmd, cwd=str(PROJECT), capture_output=True, text=True,
        timeout=2400,  # 40 min cap per evaluation
    )
    if res.returncode != 0:
        with LOG_FILE.open("a") as fh:
            fh.write(f"\n--- FAILURE for {params} ---\n")
            fh.write(res.stderr[-2000:])
        return None
    try:
        f = np.load(TRACE_DIR / "trace_fem.npz")
        return np.asarray(f["t_ms"]), np.asarray(f["v_mV"])
    except Exception as exc:
        with LOG_FILE.open("a") as fh:
            fh.write(f"\n--- npz load failure for {params}: {exc} ---\n")
        return None


def loss_from_trace(
    t_ms: np.ndarray, vm: np.ndarray, target: dict,
) -> tuple[float, dict]:
    """Compute scalar loss + diagnostic features.

    Two-regime: when V_peak < 0 the cell isn't firing, so loss = peak
    shortfall (smooth gradient toward firing). Once firing, switch to
    weighted eFEL feature loss vs NEURON target.
    """
    v_peak = float(np.max(vm))
    v_min = float(np.min(vm))
    # Reject numerically-unstable solutions before they poison BO's
    # surrogate: V_m beyond [-200, +200] mV or any NaN means the
    # solver blew up (insufficient capacitance / runaway gates / etc).
    if (
        np.isnan(vm).any()
        or v_peak > 100.0
        or v_min < -200.0
    ):
        # Cap at 100 (not 1000) so the GP surrogate isn't distorted by
        # huge loss spikes — those used to dominate the GP's posterior
        # and force pure corner-exploration of the search space.
        return 100.0, {
            "v_peak": v_peak,
            "v_min": v_min,
            "regime": "unstable",
            "rejected": True,
        }
    if v_peak < 0.0:
        # Drive toward firing — smooth penalty equal to mV below the
        # canonical AP peak (~+30 to +60). Higher peak → smaller loss.
        l = 30.0 - v_peak  # range: 60 (rest -30) to 0 (peak +30)
        return float(l), {"v_peak": v_peak, "regime": "not_firing"}

    # Firing — extract features
    feats = compute_features(t_ms, vm)

    def feat(name, default=0.0):
        v = feats.get(name)
        if v is None or len(v) == 0 or v[0] is None:
            return default
        return float(v[0])

    def tfeat(name, default=0.0):
        v = target.get(name)
        if v is None or len(v) == 0 or v[0] is None:
            return default
        return float(v[0])

    # Weighted feature loss. Weights tuned so each term contributes
    # comparable magnitude when off by ~10% of the NEURON target.
    L_height = abs(feat("AP_height") - tfeat("AP_height")) * 0.1   # mV scale
    L_timing = abs(feat("time_to_first_spike") - tfeat("time_to_first_spike")) * 1.0  # ms scale
    L_count = abs(feat("Spikecount") - tfeat("Spikecount")) * 5.0  # heavy weight on getting count right
    L_ahp = abs(feat("AHP_depth_abs") - tfeat("AHP_depth_abs")) * 0.1
    L_width = abs(feat("AP_width") - tfeat("AP_width")) * 0.5
    total = L_height + L_timing + L_count + L_ahp + L_width

    # Add raw-trace penalties for ALL firing traces (not just malformed
    # ones). Without these, eFEL-parseable but numerically-broken traces
    # — single-sample spike attempts followed by dt-step ringing —
    # could land at loss ~9 because eFEL extracts features from the
    # blip but doesn't see the post-spike ringing. Two signals:
    #   (a) post-AP ringing (high d²V/dt² variance)
    #   (b) failed repolarization (V_end far from rest)
    # Both vary smoothly with trace shape so BO gets a usable gradient
    # AND a clean AP gets near-zero penalty (low d²V/dt² + V_end~rest).
    efel_failed = (
        feats.get("AP_height") is None
        or len(feats.get("AP_height") or []) == 0
        or feats["AP_height"][0] is None
    )
    d2v = np.diff(vm, n=2)
    L_smooth = float(np.std(d2v)) * 1.0
    L_repol = abs(float(vm[-1]) - (-70.0)) * 0.2
    total += L_smooth + L_repol
    diag = {
        "v_peak": v_peak,
        "regime": "firing_malformed" if efel_failed else "firing",
        "L_height": L_height,
        "L_timing": L_timing,
        "L_count": L_count,
        "L_ahp": L_ahp,
        "L_width": L_width,
        "L_smooth": L_smooth,
        "L_repol": L_repol,
    }
    return float(total), diag


# Search space — 5 dims.
# Bounds narrowed after 14-eval BO run revealed:
#   - low cm + low gpas → numerical instability (loss=1000 spikes)
#   - low gNa or low global gNa → cell never fires (loss~50 plateau)
#   - 1000-spikes distorted the GP surrogate, causing pure
#     corner-exploration. Tightening to firing-supporting region.
SPACE = [
    Real(3.0, 10.0, name="axon_gnabar_scale"),  # was 1-10
    Real(0.3, 2.0, name="axon_gkv_scale"),      # was 0.3-3
    Real(0.5, 3.0, name="axon_gpas_scale"),     # was 0.3-3 (lowest = unstable)
    Real(0.6, 2.0, name="axon_cm_scale"),       # was 0.3-2 (lowest = unstable)
    Real(1.5, 5.0, name="global_gnabar_scale"), # was 0.5-5 (lowest = no propagation)
]
EVAL_HISTORY: list[tuple[dict, float, dict, float]] = []  # (params, loss, diag, wall_s)


def save_state() -> None:
    """Persist EVAL_HISTORY to disk after each evaluation. Format:
    {x: [[gna, gkv, gpas, cm, gnaglob], ...], y: [loss, ...]} so it
    matches scikit-optimize's x0/y0 input shape directly.
    """
    x_list = []
    y_list = []
    for params, loss, _diag, _wall in EVAL_HISTORY:
        x_list.append([
            params["axon_gnabar_scale"],
            params["axon_gkv_scale"],
            params["axon_gpas_scale"],
            params["axon_cm_scale"],
            params["global_gnabar_scale"],
        ])
        y_list.append(loss)
    STATE_FILE.write_text(json.dumps({"x": x_list, "y": y_list}, indent=2))


def parse_log_for_resume() -> tuple[list, list]:
    """Reconstruct (x, y) from the per-eval log lines as a fallback
    when STATE_FILE doesn't exist. Format match line:
        '#NNN  loss=X.XXX  v_peak=±X.XX  regime=...  params={...}'

    Drops "poison" points where v_peak > 100 mV (numerical instability
    that the loss-function sanity check now catches but earlier runs
    didn't). Resuming with these points in the GP surrogate would
    bias BO toward exploring the unstable region.
    """
    import re, ast
    if not LOG_FILE.is_file():
        return [], []
    pattern = re.compile(
        r"^#\d+\s+loss=\s*([-\d.eE]+)\s+v_peak=\s*([-\+\d.eE]+)\s+regime=(\S+).*params=({[^}]+})",
        re.MULTILINE,
    )
    x_list = []
    y_list = []
    n_dropped = 0
    for m in pattern.finditer(LOG_FILE.read_text()):
        try:
            loss = float(m.group(1))
            v_peak = float(m.group(2))
            regime = m.group(3)
            params = ast.literal_eval(m.group(4))
        except Exception:
            continue
        # Drop numerically-unstable points
        if v_peak > 100.0 or v_peak < -200.0:
            n_dropped += 1
            continue
        # Drop "firing" regime points logged under the run-4 loss
        # formula (smoothness penalty applied only when efel_failed).
        # Run-5 onward applies the smoothness penalty unconditionally
        # for firing traces, so old firing-regime losses are now
        # inconsistent. firing_malformed and not_firing/unstable are
        # still valid since their formulas didn't change.
        if regime == "firing":
            n_dropped += 1
            continue
        x_list.append([
            params["axon_gnabar_scale"],
            params["axon_gkv_scale"],
            params["axon_gpas_scale"],
            params["axon_cm_scale"],
            params["global_gnabar_scale"],
        ])
        y_list.append(loss)
    if n_dropped:
        print(f"[resume] dropped {n_dropped} poison points (V_peak out of range)")
    return x_list, y_list


def load_resume_state() -> tuple[list, list]:
    """Try STATE_FILE first; fall back to log parsing."""
    if STATE_FILE.is_file():
        d = json.loads(STATE_FILE.read_text())
        return list(d["x"]), list(d["y"])
    return parse_log_for_resume()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true",
                        help="Pick up from /tmp/ms_fit_state.json (or log if "
                             "no state file). Skip random init phase.")
    args = parser.parse_args()

    # Cleanup or preserve log/state
    if not args.resume:
        if LOG_FILE.exists():
            LOG_FILE.unlink()
        if STATE_FILE.exists():
            STATE_FILE.unlink()
        LOG_FILE.write_text(f"# Started {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    else:
        with LOG_FILE.open("a") as fh:
            fh.write(f"\n# Resumed {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    # Compute NEURON target features (uses any existing trace_neuron.npz;
    # script user is expected to have run a baseline at least once).
    target = neuron_target_features()
    print("NEURON target features:")
    for k, v in target.items():
        print(f"  {k}: {v}")
    print()
    LOG_FILE.write_text(LOG_FILE.read_text() + f"\nNEURON target: {target}\n\n")

    @use_named_args(SPACE)
    def objective(**params):
        t0 = time.time()
        out = run_fem(params)
        if out is None:
            elapsed = time.time() - t0
            EVAL_HISTORY.append((dict(params), 1e6, {"failed": True}, elapsed))
            with LOG_FILE.open("a") as fh:
                fh.write(f"FAIL params={params} wall={elapsed:.1f}s\n")
            return 1e6
        t_ms, vm = out
        loss, diag = loss_from_trace(t_ms, vm, target)
        elapsed = time.time() - t0
        EVAL_HISTORY.append((dict(params), loss, diag, elapsed))
        line = (
            f"#{len(EVAL_HISTORY):03d}  loss={loss:8.3f}  "
            f"v_peak={diag.get('v_peak', 0):+7.2f}  "
            f"regime={diag.get('regime','?')}  "
            f"params={params}  wall={elapsed:.1f}s\n"
        )
        print(line, end="")
        with LOG_FILE.open("a") as fh:
            fh.write(line)
        save_state()  # persist after each eval so we can resume
        return loss

    # Early-stopping callback: if we've found a "good enough" firing
    # match (loss < EARLY_STOP_THRESHOLD) AND we have at least 5
    # firing evaluations under our belt (so BO has data to refine
    # from), short-circuit. Returns True to halt.
    EARLY_STOP_THRESHOLD = 10.0
    MIN_EVALS = 8  # at least n_initial_points

    def early_stop(res):
        n_done = len(res.func_vals)
        best = float(res.fun)
        if n_done < MIN_EVALS:
            return False
        if best < EARLY_STOP_THRESHOLD:
            print(
                f"\nEarly stop: loss {best:.3f} < {EARLY_STOP_THRESHOLD} "
                f"after {n_done} evals."
            )
            with LOG_FILE.open("a") as fh:
                fh.write(
                    f"\nEarly stop at #{n_done}: loss={best:.3f} "
                    f"< threshold {EARLY_STOP_THRESHOLD}\n"
                )
            return True
        return False

    # Resume support: load any prior (x, y) state and feed to BO as
    # x0/y0. Skip random initialization since we already have data.
    x0 = y0 = None
    n_init = 8
    if args.resume:
        rx, ry = load_resume_state()
        if rx:
            x0, y0 = rx, ry
            # Ensure ≥ 8 total samples before surrogate kicks in (priors
            # + random init). With few priors, draw additional random
            # samples so GP has enough coverage.
            n_init = max(0, 8 - len(rx))
            print(f"Resuming from {len(rx)} prior evaluations; "
                  f"n_init={n_init} additional random samples.")
            with LOG_FILE.open("a") as fh:
                fh.write(f"# Loaded {len(rx)} prior points for resume\n")
        else:
            print("--resume given but no state/log found; starting fresh.")

    print(f"Starting BO (n_calls=30, n_initial={n_init}, early-stop loss<10)...")
    result = gp_minimize(
        objective,
        dimensions=SPACE,
        n_calls=30,
        n_initial_points=n_init,
        x0=x0,
        y0=y0,
        random_state=7,
        callback=[early_stop],
        verbose=False,
    )
    print()
    print("=" * 60)
    print(f"Best loss: {result.fun:.3f}")
    print(f"Best params:")
    for dim, val in zip(SPACE, result.x):
        print(f"  {dim.name}: {val:.3f}")
    with LOG_FILE.open("a") as fh:
        fh.write("\n" + "=" * 60 + "\n")
        fh.write(f"Best loss: {result.fun:.3f}\n")
        fh.write(f"Best params:\n")
        for dim, val in zip(SPACE, result.x):
            fh.write(f"  {dim.name}: {val:.3f}\n")


if __name__ == "__main__":
    main()
