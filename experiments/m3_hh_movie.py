"""M3 HH movie: V_m (membrane DOF dots, colored) and V_e (slice
heatmap) over time on a y=0 slice through the 20 µm × 20 µm HH
compartment.

The cell is small and (effectively) isopotential, so this is mainly
a qualitative look at the V_e signature of an action potential.
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np

from fem_neuron._validation import CylinderScenario, run_fem
from fem_neuron._validation.slice_movie import write_movie


def main():
    scen = CylinderScenario(
        L_um=20.0, diam_um=20.0,
        Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
        e_leak_mV=-70.0, v_init_mV=-65.0,
        t_stop_ms=20.0, dt_ms=0.025,
        ecs_pad_um=80.0,
        use_graded_mesh=True,
        graded_h_membrane_um=1.5,
        graded_h_outer_um=40.0,
        graded_grade_distance_um=40.0,
        I_inj_nA=0.5,
        inj_x_norm=0.5, inj_extent_norm=0.5,
        sample_x_norm=(0.0, 0.5, 1.0),
        mechanism="hh",
        direct_solver=False,
    )
    # Full ECS box: cell radius 10 + pad 80 → box ±90 in x, ±L/2 ± pad
    # in z (L=20, pad=80) → box ±90 in z.
    slice_spec = {
        "plane": "y=0",
        "bbox_um": ((-95.0, 0.0, -95.0), (95.0, 0.0, 95.0)),
        "grid_um": 1.5,
        "slice_thickness_um": 3.0,
    }

    with tempfile.TemporaryDirectory(prefix="m3_movie_") as tmp:
        res = run_fem(scen, work_dir=Path(tmp), slice_spec=slice_spec)

    snapshots = res.extra["slice_snapshots"]
    extractor = res.extra["slice_extractor"]
    # M3 has many timesteps (800); subsample to keep the video manageable
    stride = max(1, len(snapshots) // 200)
    snapshots = snapshots[::stride]
    print(f"got {len(snapshots)} snapshots (after stride={stride})")

    out_path = Path(__file__).parent / "figures" / "videos" / "m3_hh.mp4"
    write_movie(
        snapshots, extractor, out_path,
        title="M3 HH single compartment — V_m (dots) + V_e (slice)",
        fps=15,
    )


if __name__ == "__main__":
    main()
