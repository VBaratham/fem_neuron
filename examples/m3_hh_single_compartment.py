"""M3: HH single compartment — trigger an action potential and compare AP shape vs NEURON.

Drives the FEM simulation through the `from fem_neuron import h` shim — the
same NEURON-style API a user would write. Then runs the equivalent script
through real NEURON for comparison.

Setup:
- A short fat cylinder (L=20 µm, d=20 µm) approximating a single isopotential
  compartment (no spatial cable structure). λ ≫ L, so V_m is uniform.
- HH mechanism (Na, K, leak).
- Continuous depolarizing current (~0.5 nA) to trigger repetitive firing.
- Compare V_m(t) at the center of the compartment.

Note: cgx's HH uses Nernst potentials computed from concentrations
(E_Na ≈ +64 mV, E_K ≈ -90 mV at default concentrations). We override
NEURON's hh ena/ek to match for an apples-to-apples AP shape comparison.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def run_via_shim() -> tuple[np.ndarray, np.ndarray]:
    """Run the FEM HH single-compartment via fem_neuron's h shim."""
    from fem_neuron import h

    # Reset shim state (singleton: clear any prior section/clamp/vec collected)
    h._sections = []
    h._iclamps = []
    h._vectors = []
    h._v_init = None

    sec = h.Section(name="cyl")
    sec.L = 20.0
    sec.diam = 20.0
    sec.Ra = 100.0
    sec.cm = 1.0
    sec.nseg = 1
    sec.insert("hh")
    # Match cgx's Nernst E values for direct AP shape comparison
    for seg in sec:
        seg.ena = 64.0
        seg.ek = -90.0

    clamp = h.IClamp(sec(0.5))
    clamp.delay = 0.0
    clamp.dur = 20.0
    clamp.amp = 0.5

    v_vec = h.Vector().record(sec(0.5)._ref_v)
    t_vec = h.Vector().record(h._ref_t)

    h.dt = 0.025
    h.finitialize(-65.0)
    h.continuerun(20.0)

    return np.array(t_vec.to_python()), np.array(v_vec.to_python())


def run_via_neuron() -> tuple[np.ndarray, np.ndarray]:
    """Run the same simulation in real NEURON."""
    from neuron import h

    h.load_file("stdrun.hoc")
    sec = h.Section(name="cyl")
    sec.L = 20.0
    sec.diam = 20.0
    sec.Ra = 100.0
    sec.cm = 1.0
    sec.nseg = 1
    sec.insert("hh")
    for seg in sec:
        seg.ena = 64.0
        seg.ek = -90.0

    clamp = h.IClamp(sec(0.5))
    clamp.delay = 0.0
    clamp.dur = 20.0
    clamp.amp = 0.5

    v_vec = h.Vector().record(sec(0.5)._ref_v)
    t_vec = h.Vector().record(h._ref_t)

    h.dt = 0.025
    h.finitialize(-65.0)
    h.continuerun(20.0)
    return np.array(t_vec.to_python()), np.array(v_vec.to_python())


def main():
    fig_dir = Path(__file__).parent / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("Running NEURON HH ...")
    t_neu, v_neu = run_via_neuron()
    print(f"  V_m_NEURON range: {v_neu.min():.2f} to {v_neu.max():.2f} mV")

    print("Running FEM HH (via fem_neuron.h shim) ...")
    t_fem, v_fem = run_via_shim()
    print(f"  V_m_FEM range: {v_fem.min():.2f} to {v_fem.max():.2f} mV")

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(t_neu, v_neu, "--", color="C1", label="NEURON HH", linewidth=1.5)
    ax.plot(t_fem, v_fem, "-", color="C0", label="FEM HH (via fem_neuron.h)", linewidth=1.5)
    ax.set_xlabel("t [ms]")
    ax.set_ylabel("V_m [mV]")
    ax.set_title("M3 — HH single compartment AP, I_inj=0.5 nA (driven via h shim)")
    ax.legend(loc="best", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = fig_dir / "m3_hh_single_compartment.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"figure saved to {out}")


if __name__ == "__main__":
    main()
