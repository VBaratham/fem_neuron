"""Sweep ECS-pad thickness to test the 'current shortcuts via short ECS path' hypothesis.

Idea: in our 3D FEM the grounded outer wall is at distance ecs_pad_um from
the cylinder lateral surface. Current can leak through the nearest membrane
patch and immediately reach ground via a short ECS path — bypassing the
axial spread the cable equation forces. Pushing the wall further away should
make ECS resistance higher, reduce the shortcut, and let V_m at the injection
recover toward NEURON's value.

Compute budget: n_lateral scales to keep ~3-4 µm cells across the cylinder;
each scenario runs ~5 τ_m (50 ms) with the iterative solver.
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np

from fem_neuron._validation import CylinderScenario, run_fem, run_neuron


def main():
    fig_dir = Path(__file__).parent / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    base_kwargs = dict(
        L_um=1000.0, diam_um=10.0,
        Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
        e_leak_mV=-70.0, v_init_mV=-70.0,
        t_stop_ms=50.0, dt_ms=0.5,           # 5 τ_m, 100 steps — fast magnitude check
        sample_x_norm=(0.0, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0),
        I_inj_nA=0.5, inj_x_norm=0.0, inj_extent_norm=0.10,
        direct_solver=False,                 # iterative for speed
    )

    # Sweep ecs_pad. Keep cell size roughly constant: cell_um ≈ (R + ecs_pad) / (n_lateral / 2)
    # → n_lateral ≈ 2*(R + ecs_pad)/cell_um. For 3 µm cells and R=5 µm:
    #   ecs_pad=10  → n_lateral=10
    #   ecs_pad=30  → n_lateral=23
    #   ecs_pad=60  → n_lateral=43 (slow but tractable with iterative)
    sweep = [
        (10.0, 10),   # baseline (current)
        (30.0, 22),
        (60.0, 42),
    ]

    print("Running NEURON once (independent of ecs_pad)...")
    neu = run_neuron(CylinderScenario(**base_kwargs))
    v_inj_neuron = neu.V_m_xt_V[0, -1] * 1e3
    v_far_neuron = neu.V_m_xt_V[-1, -1] * 1e3
    print(f"  NEURON  V_m at inj = {v_inj_neuron:.2f} mV, at far = {v_far_neuron:.2f} mV")

    results = []
    for ecs_pad, n_lateral in sweep:
        print(f"\n=== ecs_pad={ecs_pad} µm, n_lateral={n_lateral} ===")
        with tempfile.TemporaryDirectory(prefix=f"fem_pad{int(ecs_pad)}_") as tmp:
            scenario = CylinderScenario(
                **base_kwargs,
                ecs_pad_um=ecs_pad,
                n_lateral=n_lateral,
            )
            fem = run_fem(scenario, work_dir=Path(tmp))
        v_inj_fem = fem.V_m_xt_V[0, -1] * 1e3
        v_far_fem = fem.V_m_xt_V[-1, -1] * 1e3
        results.append((ecs_pad, n_lateral, v_inj_fem, v_far_fem))
        print(f"  FEM  V_m at inj = {v_inj_fem:.2f} mV, at far = {v_far_fem:.2f} mV")
        print(f"       (gap to NEURON at inj: {v_inj_fem - v_inj_neuron:+.2f} mV)")

    # ---- summary plot ----
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    pads = [r[0] for r in results]
    v_inj_fem_vals = [r[2] for r in results]
    v_far_fem_vals = [r[3] for r in results]
    ax.plot(pads, v_inj_fem_vals, "o-", label="FEM V_m at injection", linewidth=1.6)
    ax.plot(pads, v_far_fem_vals, "s--", label="FEM V_m at far end", linewidth=1.4)
    ax.axhline(v_inj_neuron, color="C1", linestyle=":", linewidth=1.2,
               label=f"NEURON V_m at inj = {v_inj_neuron:.1f} mV")
    ax.axhline(v_far_neuron, color="C2", linestyle=":", linewidth=1.2,
               label=f"NEURON V_m at far = {v_far_neuron:.1f} mV")
    ax.axhline(-70, color="k", linestyle=":", linewidth=0.6, alpha=0.5, label="E_leak")
    ax.set_xlabel("ECS pad thickness [µm]")
    ax.set_ylabel("V_m at t=50 ms [mV]")
    ax.set_title("FEM V_m response vs ECS box size (recovering NEURON's V_e=0 limit)")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = fig_dir / "m1_ecs_pad_sweep.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"\n✅ saved {out}")


if __name__ == "__main__":
    main()
