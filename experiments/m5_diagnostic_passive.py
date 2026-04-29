"""Diagnostic: passive multi-section cable through branched mesher with M&S
config knobs. Isolates whether the V_m-stuck-at-rest issue on M&S j7 is
caused by:

  - large section count (87 sections vs 3 for Y-junction tests)
  - simplify_pt3d_polyline (collapses per-section pt3d to first+last)
  - polygonal_prism primitive (vs cylinder_cone)
  - per-section gamma_tags + per_section_mechanisms dispatch
  - something else mesher-specific to M&S geometry

Walks a 5-section passive linear chain through the branched
mesher under the M&S config, with 0.07 nA IClamp injection at the
"soma" (first section). Records V_m at soma(0.5) and reports the
final value. Expected: ~7 mV steady-state deflection.

Run::

    python -u examples/m5_diagnostic_passive.py
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np


def run_passive_chain(
    label: str,
    n_sections: int,
    simplify_pt3d: bool,
    primitive_shape: str,
    h_membrane_um: float,
    cross_section_n: int = 8,
):
    """One trial: passive linear chain through the branched dispatch."""
    from fem_neuron import config
    from fem_neuron.mesh.branched import SectionPath
    from fem_neuron._validation.branched_compare import (
        BranchedScenario, run_fem_branched,
    )

    config.reset()
    config.mesh.primitive_shape = primitive_shape
    config.mesh.cross_section_n = cross_section_n
    config.mesh.h_membrane_um = h_membrane_um
    config.mesh.simplify_pt3d_polyline = simplify_pt3d
    config.solver.reassemble_lhs_every = 5

    # Build a linear chain along z. First section is "soma" — wider
    # diameter to mirror M&S geometry (23 µm soma + thinner dendrites).
    sections = []
    z = 0.0
    diams = [23.0] + [3.0] * (n_sections - 1)  # M&S-style: fat soma + thin dendrites
    lens = [10.5] + [50.0] * (n_sections - 1)  # ditto
    for i in range(n_sections):
        # Sub-sample pt3d so simplify_pt3d has something to simplify.
        n_pt3d = 5
        pts = np.array([
            [0.0, 0.0, z + j * lens[i] / (n_pt3d - 1)]
            for j in range(n_pt3d)
        ])
        sections.append(SectionPath(
            points_um=pts, diameters_um=np.full(n_pt3d, diams[i]),
        ))
        z += lens[i]

    # Inject at the soma (first section) center.
    inj_xyz = (0.0, 0.0, lens[0] / 2)
    inj_radius_um = max(2.0, diams[0] / 2.0)  # use radius, not diameter

    # V_m sample at soma center (membrane surface, just outside ICS).
    v_sample = (diams[0] / 2 + 0.5, 0.0, lens[0] / 2)

    scen = BranchedScenario(
        sections=sections,
        Rm_ohm_cm2=30000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
        e_leak_mV=-70.0, v_init_mV=-70.0,
        t_stop_ms=5.0, dt_ms=0.025,
        mechanism="passive",
        I_inj_nA=0.07,
        inj_position_um=inj_xyz,
        inj_radius_um=inj_radius_um,
        sample_positions_um=(v_sample,),
    )
    print(f"\n{'=' * 72}\n{label}\n{'=' * 72}", flush=True)
    print(f"  config: primitive_shape={primitive_shape}, simplify_pt3d={simplify_pt3d}, "
          f"h_membrane={h_membrane_um}, n_sides={cross_section_n}, "
          f"n_sections={n_sections}", flush=True)
    print(f"  expected V_m steady-state: ~{0.07 * 30000 / sum(np.pi * d * L for d, L in zip(diams, lens)) / 1e2 :.1f} mV deflection",
          flush=True)
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix=f"diag_{label}_") as tmp:
        res = run_fem_branched(scen, work_dir=Path(tmp))
    elapsed = time.time() - t0
    v = res.V_m_xt_V[0, :] * 1e3
    print(f"  V_m: init={v[0]:.4f}, peak={v.max():.4f}, trough={v.min():.4f}, "
          f"final={v[-1]:.4f} mV (deflection {v[-1] - v[0]:+.4f} mV)",
          flush=True)
    print(f"  wall: {elapsed:.1f}s", flush=True)
    return v[-1] - v[0]


def main():
    rows = []
    # Trial 1: Y-junction-like baseline (3 sections, no simplify, cylinder_cone)
    rows.append(("baseline_cylinder_cone",
                 run_passive_chain("baseline (3 sec, cylinder_cone, no simplify)",
                                   n_sections=3,
                                   simplify_pt3d=False,
                                   primitive_shape="cylinder_cone",
                                   h_membrane_um=2.5)))

    # Trial 2: Same but with simplify_pt3d
    rows.append(("simplify_cylinder_cone",
                 run_passive_chain("simplify_pt3d (3 sec, cylinder_cone, simplify)",
                                   n_sections=3,
                                   simplify_pt3d=True,
                                   primitive_shape="cylinder_cone",
                                   h_membrane_um=2.5)))

    # Trial 3: Same but with polygonal_prism
    rows.append(("polygonal_no_simplify",
                 run_passive_chain("polygonal (3 sec, polygonal_prism, no simplify)",
                                   n_sections=3,
                                   simplify_pt3d=False,
                                   primitive_shape="polygonal_prism",
                                   h_membrane_um=2.5)))

    # Trial 4: M&S-config equivalent (3 sec, polygonal+simplify, h=3.0, N=8)
    rows.append(("ms_config_3sec",
                 run_passive_chain("ms_config (3 sec, polygonal+simplify, h=3.0)",
                                   n_sections=3,
                                   simplify_pt3d=True,
                                   primitive_shape="polygonal_prism",
                                   h_membrane_um=3.0,
                                   cross_section_n=8)))

    # Trial 5: Scale up to many sections (mimics M&S 87 — but only passive)
    rows.append(("ms_config_30sec",
                 run_passive_chain("ms_config (30 sec, polygonal+simplify, h=3.0)",
                                   n_sections=30,
                                   simplify_pt3d=True,
                                   primitive_shape="polygonal_prism",
                                   h_membrane_um=3.0,
                                   cross_section_n=8)))
    # Trial 6: Bisect — 10 sections
    rows.append(("ms_config_10sec",
                 run_passive_chain("ms_config (10 sec, polygonal+simplify, h=3.0)",
                                   n_sections=10,
                                   simplify_pt3d=True,
                                   primitive_shape="polygonal_prism",
                                   h_membrane_um=3.0,
                                   cross_section_n=8)))
    # Trial 7: Bisect — 5 sections
    rows.append(("ms_config_5sec",
                 run_passive_chain("ms_config (5 sec, polygonal+simplify, h=3.0)",
                                   n_sections=5,
                                   simplify_pt3d=True,
                                   primitive_shape="polygonal_prism",
                                   h_membrane_um=3.0,
                                   cross_section_n=8)))
    # Trial 8: 30 sections WITHOUT simplify — does pt3d preservation help?
    rows.append(("ms_config_30sec_nosimplify",
                 run_passive_chain("ms_config (30 sec, polygonal, NO simplify, h=3.0)",
                                   n_sections=30,
                                   simplify_pt3d=False,
                                   primitive_shape="polygonal_prism",
                                   h_membrane_um=3.0,
                                   cross_section_n=8)))
    # Trial 9: 30 sections with cylinder_cone (no polygonal)
    rows.append(("ms_30sec_cyl_simplify",
                 run_passive_chain("ms_config (30 sec, cylinder_cone+simplify, h=3.0)",
                                   n_sections=30,
                                   simplify_pt3d=True,
                                   primitive_shape="cylinder_cone",
                                   h_membrane_um=3.0,
                                   cross_section_n=8)))
    # Trial 10: 20 sections (between 10 working and 30 broken)
    rows.append(("ms_config_20sec",
                 run_passive_chain("ms_config (20 sec, polygonal+simplify, h=3.0)",
                                   n_sections=20,
                                   simplify_pt3d=True,
                                   primitive_shape="polygonal_prism",
                                   h_membrane_um=3.0,
                                   cross_section_n=8)))

    print(f"\n{'=' * 72}\nSUMMARY\n{'=' * 72}")
    print(f"{'label':<28} {'V_m deflection (mV)':>20}")
    for label, deflection in rows:
        print(f"{label:<28} {deflection:>20.4f}")


if __name__ == "__main__":
    raise SystemExit(main())
