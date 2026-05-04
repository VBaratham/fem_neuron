"""Plot all Picard-tier traces overlaid with NEURON for comparison.

Includes completed full traces + partial traces (in-progress runs).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

PROJECT = Path("/Users/vbaratham/claude/fem_neuron")
TRACE_DIR = PROJECT / "comparisons/ms_j7"
FIG_DIR = PROJECT / "docs/figs"


def load_trace(p: Path):
    if not p.is_file():
        return None
    f = np.load(p)
    if "v_mV" in f.files and "t_ms" in f.files:
        # full or partial format
        return f["t_ms"], f["v_mV"]
    return None


def main():
    n = np.load(TRACE_DIR / "trace_neuron.npz")
    target_t, target_v = n["t_ms"], n["v_mV"]

    sources = [
        # (label, path, partial?, color, linestyle)
        ("NEURON (target)",        TRACE_DIR / "trace_neuron.npz",                       False, "k",  "-",  2.0),
        ("BO #007 (gNa×27 eq.)",   TRACE_DIR / "trace_fem_picard.npz",                   False, "C0", "-",  1.0),
        ("Tier 1 vanilla, dt=0.025", TRACE_DIR / "trace_fem_picard_vanilla.npz",        False, "C1", "-",  1.0),
        ("Tier 2 ×3 modest",       TRACE_DIR / "trace_fem_picard_tier2.npz",             False, "C2", "-",  1.0),
        ("Tier 3 vanilla, dt=0.005", TRACE_DIR / "trace_fem_picard_tier3_dt01.npz",      False, "C3", "-",  1.0),
        ("Tier 4 vanilla + gKv×0.1", TRACE_DIR / "trace_fem_picard_tier4_lowK.npz",      False, "C4", "-",  1.0),
        ("Tier 5 gNa×5 + gKv×0.1 (FIRES)", TRACE_DIR / "trace_fem_picard_tier5_extreme.npz", False, "C5", "-",  1.4),
        ("Tier 5b gNa×5 + gKv×0.5", TRACE_DIR / "trace_fem_picard_tier5b_K05.npz",       False, "C6", "-",  1.0),
        ("Tier 5c gNa×5 + gKv×1.0 (in progress)", TRACE_DIR / "trace_fem_partial_tier5c_K10.npz", True, "C7", "--", 1.0),
    ]

    fig, ax = plt.subplots(figsize=(13, 7))
    for label, path, _partial, color, ls, lw in sources:
        out = load_trace(path)
        if out is None:
            print(f"missing: {path}")
            continue
        t, v = out
        # Mark whether this is a 5ms trace; trim plot to first 5 ms
        m = t <= 5.0
        ax.plot(t[m], v[m], label=label, color=color, linestyle=ls, lw=lw, alpha=0.85)

    ax.axhline(y=-70, color="grey", linestyle=":", alpha=0.4)
    ax.axhline(y=0, color="grey", linestyle=":", alpha=0.4)
    ax.axvline(x=1.0, color="grey", linestyle=":", alpha=0.4, label="stim onset")
    ax.set_xlabel("t (ms)")
    ax.set_ylabel("V_m at iseg(0.5) (mV)")
    ax.set_title("M&S j7 — Picard tier comparison vs NEURON target")
    ax.legend(loc="lower right", fontsize=8, ncols=2)
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 5)
    fig.tight_layout()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "ms_j7_picard_all_tiers.png"
    fig.savefig(out, dpi=140)
    print(f"\nFigure → {out}")


if __name__ == "__main__":
    main()
