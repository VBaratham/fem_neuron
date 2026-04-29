"""M6 validation: codegen-emitted HH vs cgx hand-written HH vs NEURON.

Runs the M3 single-compartment HH setup (L=20 µm, d=20 µm, I_inj=0.5 nA,
20 ms) three times:

    1. NEURON (gold standard, hh.mod via the actual NEURON solver,
       ena/ek overridden to match cgx's Nernst E values for an apples-
       to-apples FEM comparison)
    2. cgx hand-written `HodgkinHuxley` IonicModel (M3 baseline)
    3. `fem_neuron.mechanisms._generated.hh.HhGenerated` —
       output of `python -m fem_neuron.compile_mods` on NEURON's
       hh.mod (M6 codegen artifact)

Compares V_m at sec(0.5) across all three, prints the peak / AHP /
inter-spike-interval differences, and saves a 3-trace overlay to
`figures/m6_hh_generated_compare.png`.

Acceptance: codegen HH should match NEURON at least as well as cgx
HH does (~2-3 mV at peak/AHP per the M3 milestone), and ideally
better — hh.mod has a nonspecific `il` leak rather than cgx's
per-ion leak split, so the codegen path zeros cgx's per-ion leaks
and routes `il = gl*(v - el)` through the Cl carrier (handled in
`cylinder_compare.py` for `mechanism="hh_generated"`).
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np


def main():
    fig_dir = Path(__file__).parent / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    from fem_neuron._validation import CylinderScenario, run_fem, run_neuron

    base = dict(
        L_um=20.0, diam_um=20.0,
        Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
        e_leak_mV=-65.0, v_init_mV=-65.0,
        t_stop_ms=20.0, dt_ms=0.025,
        sample_x_norm=(0.0, 0.5, 1.0),
        I_inj_nA=0.5, inj_x_norm=0.5, inj_extent_norm=1.0,
        direct_solver=False,
    )

    print("Running NEURON HH (gold) ...")
    t0 = time.time()
    neu = run_neuron(CylinderScenario(**base, mechanism="hh"))
    print(f"  done in {time.time()-t0:.1f}s — V_m at center: "
          f"{neu.V_m_xt_V[1].min()*1e3:.2f} to {neu.V_m_xt_V[1].max()*1e3:.2f} mV")

    print("Running FEM with cgx hand-written HH ...")
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="fem_m6_cgx_") as tmp:
        fem_cgx = run_fem(CylinderScenario(**base, mechanism="hh"), work_dir=Path(tmp))
    print(f"  done in {time.time()-t0:.1f}s — V_m at center: "
          f"{fem_cgx.V_m_xt_V[1].min()*1e3:.2f} to {fem_cgx.V_m_xt_V[1].max()*1e3:.2f} mV")

    print("Running FEM with codegen-emitted HhGenerated ...")
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="fem_m6_gen_") as tmp:
        fem_gen = run_fem(CylinderScenario(**base, mechanism="hh_generated"), work_dir=Path(tmp))
    print(f"  done in {time.time()-t0:.1f}s — V_m at center: "
          f"{fem_gen.V_m_xt_V[1].min()*1e3:.2f} to {fem_gen.V_m_xt_V[1].max()*1e3:.2f} mV")

    # All three: V_m at sec(0.5) (index 1 of sample_x_norm).
    t_neu_ms = neu.t_s * 1e3
    v_neu_mV = neu.V_m_xt_V[1] * 1e3
    t_fem_ms = fem_cgx.t_s * 1e3  # FEM time grid is the same for both FEM runs
    v_cgx_mV = fem_cgx.V_m_xt_V[1] * 1e3
    v_gen_mV = fem_gen.V_m_xt_V[1] * 1e3

    # Resample NEURON onto FEM time grid for a clean diff.
    v_neu_on_fem = np.interp(t_fem_ms, t_neu_ms, v_neu_mV)
    diff_cgx_neu = v_cgx_mV - v_neu_on_fem
    diff_gen_neu = v_gen_mV - v_neu_on_fem
    diff_gen_cgx = v_gen_mV - v_cgx_mV

    print()
    print(f"{'metric':<40s}  {'cgx HH':>12s}  {'gen HH':>12s}")
    print("-" * 70)
    print(f"{'peak V_m [mV]':<40s}  {v_cgx_mV.max():12.3f}  {v_gen_mV.max():12.3f}")
    print(f"{'min V_m (AHP) [mV]':<40s}  {v_cgx_mV.min():12.3f}  {v_gen_mV.min():12.3f}")
    print(f"{'peak diff vs NEURON [mV]':<40s}  "
          f"{np.abs(diff_cgx_neu).max():12.3f}  {np.abs(diff_gen_neu).max():12.3f}")
    print(f"{'RMS diff vs NEURON [mV]':<40s}  "
          f"{np.sqrt(np.mean(diff_cgx_neu**2)):12.3f}  {np.sqrt(np.mean(diff_gen_neu**2)):12.3f}")
    print(f"{'gen vs cgx peak diff [mV]':<40s}  "
          f"{'':>12s}  {np.abs(diff_gen_cgx).max():12.3f}")

    import matplotlib.pyplot as plt
    fig, (ax_v, ax_d) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True,
                                       gridspec_kw={"height_ratios": [2.5, 1]})

    ax_v.plot(t_neu_ms, v_neu_mV, "-", color="k", linewidth=1.4,
              label="NEURON (gold)")
    ax_v.plot(t_fem_ms, v_cgx_mV, "--", color="C0", linewidth=1.4,
              label="FEM cgx HH (hand-written)")
    ax_v.plot(t_fem_ms, v_gen_mV, ":", color="C3", linewidth=1.6,
              label="FEM HhGenerated (M6 codegen)")
    ax_v.set_ylabel("V_m at sec(0.5) [mV]")
    ax_v.set_title("M6: codegen-emitted HH vs cgx hand-written vs NEURON",
                   fontsize=11)
    ax_v.legend(loc="best", fontsize=10)
    ax_v.grid(alpha=0.3)

    ax_d.plot(t_fem_ms, diff_cgx_neu, "-", color="C0", linewidth=1.2,
              label="cgx − NEURON")
    ax_d.plot(t_fem_ms, diff_gen_neu, "-", color="C3", linewidth=1.2,
              label="generated − NEURON")
    ax_d.axhline(0, color="k", linewidth=0.5, alpha=0.5)
    ax_d.set_xlabel("t [ms]")
    ax_d.set_ylabel("ΔV_m [mV]")
    ax_d.legend(loc="best", fontsize=10)
    ax_d.grid(alpha=0.3)

    fig.tight_layout()
    out = fig_dir / "m6_hh_generated_compare.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"\nfigure saved to {out}")


if __name__ == "__main__":
    main()
