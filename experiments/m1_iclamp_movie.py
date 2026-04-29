"""M1 IClamp movie: V_m (membrane DOF dots, colored) and V_e (slice
heatmap) over time on a y=0 slice through the L=1000 µm passive
cylinder.

Uses the cylinder_compare path (uniform mesh) — quick to mesh and
adequate for a visual qualitative reading of how V_e propagates in
the ECS during a sustained IClamp.
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np

from fem_neuron._validation import CylinderScenario, run_fem
from fem_neuron._validation.slice_movie import write_movie


def main():
    scen = CylinderScenario(
        L_um=1000.0, diam_um=10.0,
        Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
        e_leak_mV=-70.0, v_init_mV=-70.0,
        t_stop_ms=50.0, dt_ms=0.5,
        ecs_pad_um=200.0,
        # Graded gmsh mesh: cylinder gets fine cells (h_membrane=2.5) so
        # the ICS predicate finds plenty of cells near the cap.
        use_graded_mesh=True,
        graded_h_membrane_um=2.5,
        graded_h_outer_um=80.0,
        graded_grade_distance_um=200.0,
        I_inj_nA=0.5,
        inj_x_norm=0.05, inj_extent_norm=0.1,
        sample_x_norm=(0.0, 0.25, 0.5, 0.75, 1.0),
        direct_solver=False,
    )
    # y=0 slice covering the FULL ECS box: cable extent ±L/2 plus pad
    # in z, and ±(R+pad) in x. With L=1000, R=5, pad=200 → box is
    # ±205 µm in x, ±700 µm in z.
    slice_spec = {
        "plane": "y=0",
        "bbox_um": ((-210.0, 0.0, -710.0), (210.0, 0.0, 710.0)),
        "grid_um": 4.0,
        "slice_thickness_um": 8.0,
    }

    with tempfile.TemporaryDirectory(prefix="m1_movie_") as tmp:
        res = run_fem(scen, work_dir=Path(tmp), slice_spec=slice_spec)

    snapshots = res.extra["slice_snapshots"]
    extractor = res.extra["slice_extractor"]
    print(f"got {len(snapshots)} snapshots")

    out_path = Path(__file__).parent / "figures" / "videos" / "m1_iclamp.mp4"
    write_movie(
        snapshots, extractor, out_path,
        title="M1 IClamp passive — V_m (dots) + V_e (slice)",
        fps=12,
    )


if __name__ == "__main__":
    main()
