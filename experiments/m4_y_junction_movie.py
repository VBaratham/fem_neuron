"""Render an MP4 of V_m (colored membrane DOFs) and V_e (heatmap) on a
2D slice through the M4 Y-junction over time. Uses the same scenario
as `m4_y_junction_compare.py`.

Slice: y=0 plane (contains the parent axis at x=0, z∈[0,200], plus the
two daughters at z=200, x∈[-200,200]). The full Y is captured in one
frame.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np


def main():
    from fem_neuron.mesh.branched import SectionPath
    from fem_neuron._validation.branched_compare import (
        BranchedScenario, run_fem_branched,
    )
    from fem_neuron._validation.slice_movie import write_movie

    parent = SectionPath(
        points_um=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 200.0]]), diameter_um=4.0,
    )
    ch1 = SectionPath(
        points_um=np.array([[0.0, 0.0, 200.0], [200.0, 0.0, 200.0]]), diameter_um=4.0,
    )
    ch2 = SectionPath(
        points_um=np.array([[0.0, 0.0, 200.0], [-200.0, 0.0, 200.0]]), diameter_um=4.0,
    )

    scen = BranchedScenario(
        sections=[parent, ch1, ch2],
        Rm_ohm_cm2=10_000.0, Cm_uF_cm2=1.0, Ra_ohm_cm=100.0,
        e_leak_mV=-70.0, v_init_mV=-70.0,
        t_stop_ms=50.0, dt_ms=0.5,
        mechanism="passive",
        I_inj_nA=0.5,
        inj_position_um=(0.0, 0.0, 0.0),
        inj_radius_um=10.0,
        ecs_pad_um=100.0,
        graded_h_membrane_um=2.5,
        graded_h_outer_um=40.0,
        graded_grade_distance_um=60.0,
        sample_positions_um=(),
        outer_wall_bc="dirichlet",
        dirichlet_concentrations_at_wall=False,
    )

    # y=0 slice covering the FULL ECS box. With cell extent x∈[-200,200],
    # z∈[0,200] and pad=100, the box is x∈[-300,300], z∈[-100,300]. We
    # already covered that bbox; making it explicit.
    slice_spec = {
        "plane": "y=0",
        "bbox_um": ((-310.0, 0.0, -110.0), (310.0, 0.0, 310.0)),
        "grid_um": 2.0,
        "slice_thickness_um": 6.0,
    }

    with tempfile.TemporaryDirectory(prefix="fem_y_movie_") as tmp:
        res = run_fem_branched(scen, work_dir=Path(tmp), slice_spec=slice_spec)

    snapshots = res.extra["slice_snapshots"]
    extractor = res.extra["slice_extractor"]
    print(f"got {len(snapshots)} slice snapshots")

    out_path = Path(__file__).parent / "figures" / "videos" / "m4_y_junction.mp4"
    write_movie(
        snapshots, extractor, out_path,
        title="M4 Y-junction passive — V_m (membrane dots) + V_e (slice)",
        fps=12,
    )


if __name__ == "__main__":
    main()
