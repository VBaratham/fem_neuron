"""Decisive test: drive a net current through cgx's KNP-EMI on a simple 2D
unit-square mesh and inspect phi_e structure.

The upstream cgx test (`electric_potential_norms_iterative_solver.py`) runs
HH at rest with no net current, where phi_e ≈ uniform throughout the domain
is the correct steady-state. This script adds a localized IClamp source
in the ICS region — analogous to our M1 setup but on a much simpler 2D
mesh — to exercise the variational form's response to a net current.

If phi_e shows a smooth gradient from membrane to outer wall (Poisson-like),
cgx's form is correct and our M1 issue is geometry/mesh-specific. If phi_e
is uniform-bulk + boundary-layer like our M1 result, the issue is in the
variational form itself (probably the line 651 trace term).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import dolfinx


def main():
    fig_dir = Path(__file__).parent / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    from CGx.KNPEMI.KNPEMIx_solver import SolverKNPEMI
    from CGx.KNPEMI.KNPEMIx_problem import ProblemKNPEMI
    from CGx.KNPEMI.KNPEMIx_ionic_model import HodgkinHuxley
    from fem_neuron.mechanisms import apply_intracellular_current_injection

    # Build a copy of the upstream config but with dirichlet_bcs=True so we
    # have a defined ground at the box wall (mimicking our M1 setup).
    import yaml, tempfile
    src_cfg = (
        Path(__file__).parent.parent
        / "src/fem_neuron/_vendor/cgx/src/CGx/KNPEMI/configs/tests/electric_potential_norms_iterative_solver.yaml"
    )
    cfg_dict = yaml.safe_load(src_cfg.read_text())
    cfg_dict["dirichlet_bcs"] = True
    # Run for ~5 ms instead of 250 µs so the system has time to reach
    # a quasi-steady-state response to the IClamp.
    cfg_dict["dt"] = 5e-5
    cfg_dict["time_steps"] = 100
    tmpdir = Path(tempfile.mkdtemp())
    out_cfg = tmpdir / "cfg.yaml"
    out_cfg.write_text(yaml.safe_dump(cfg_dict))

    problem = ProblemKNPEMI(config_file=str(out_cfg))
    HH = HodgkinHuxley(problem)
    problem.set_initial_conditions()

    # Localize IClamp to a small corner of the ICS (lower-left quadrant) so
    # the source has spatial structure. Mesh is in METERS (cgx scales by
    # mesh_conversion_factor=1e-6); ICS spans 0.26e-6 to 0.74e-6.
    apply_intracellular_current_injection(
        problem,
        region_predicate=lambda c: (c[0] < 0.4e-6) & (c[1] < 0.4e-6),
        I_inj_nA=0.5,
    )

    problem.init_ionic_models([HH])
    problem.setup_variational_form()
    problem.solver_config["view_ksp"] = False
    solver = SolverKNPEMI(problem, solver_config=problem.solver_config)
    solver.solve()

    # Inspect phi_e structure
    fdim = problem.mesh.topology.dim - 1
    tdim = problem.mesh.topology.dim
    fs = problem.wh[1][problem.N_ions].function_space
    ecs_cells = problem.subdomains.indices[problem.subdomains.values == 2]
    ecs_dofs = dolfinx.fem.locate_dofs_topological(fs, tdim, ecs_cells)
    mem_facets = problem.boundaries.indices[problem.boundaries.values == 4]
    mem_dofs = dolfinx.fem.locate_dofs_topological(fs, fdim, mem_facets)
    bnd_facets = problem.boundaries.indices[problem.boundaries.values == 3]
    bnd_dofs = dolfinx.fem.locate_dofs_topological(fs, fdim, bnd_facets)
    ecs_only = np.setdiff1d(ecs_dofs, np.union1d(mem_dofs, bnd_dofs))

    coords = fs.tabulate_dof_coordinates()
    phi_e_arr = problem.wh[1][problem.N_ions].x.array

    print()
    print("=" * 72)
    print("2D KNP-EMI HH + IClamp on unit square — phi_e structure")
    print("=" * 72)
    print(f"Mesh: {coords.shape[0]} nodes; ICS={(problem.subdomains.values == 1).sum()} cells, "
          f"ECS={(problem.subdomains.values == 2).sum()} cells")
    print(f"phi_e at boundary DOFs (Dirichlet): "
          f"min={phi_e_arr[bnd_dofs].min()*1e6:+.3f} µV, "
          f"max={phi_e_arr[bnd_dofs].max()*1e6:+.3f} µV")
    print(f"phi_e at membrane DOFs: "
          f"min={phi_e_arr[mem_dofs].min()*1e6:+.3f} µV, "
          f"max={phi_e_arr[mem_dofs].max()*1e6:+.3f} µV")
    print(f"phi_e at ECS-bulk DOFs: "
          f"min={phi_e_arr[ecs_only].min()*1e6:+.3f} µV, "
          f"max={phi_e_arr[ecs_only].max()*1e6:+.3f} µV, "
          f"mean={phi_e_arr[ecs_only].mean()*1e6:+.3f} µV, "
          f"std={phi_e_arr[ecs_only].std()*1e6:.3f} µV")

    # Spatial structure: histogram of values, and scatter plot
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    ax = axes[0]
    sc = ax.scatter(coords[ecs_only, 0], coords[ecs_only, 1],
                    c=phi_e_arr[ecs_only] * 1e6, s=20, cmap="viridis")
    ax.scatter(coords[mem_dofs, 0], coords[mem_dofs, 1],
               c=phi_e_arr[mem_dofs] * 1e6, s=15, marker="s",
               edgecolors="red", linewidths=0.5, cmap="viridis")
    ax.scatter(coords[bnd_dofs, 0], coords[bnd_dofs, 1],
               c=phi_e_arr[bnd_dofs] * 1e6, s=10, marker="x", cmap="viridis")
    plt.colorbar(sc, ax=ax, label="phi_e [µV]")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("phi_e at ECS DOFs (membrane red squares, wall x)")
    ax.set_aspect("equal")

    ax = axes[1]
    ax.hist(phi_e_arr[ecs_only] * 1e6, bins=50, alpha=0.7, label="ECS bulk")
    ax.hist(phi_e_arr[mem_dofs] * 1e6, bins=50, alpha=0.7, label="membrane")
    ax.set_xlabel("phi_e [µV]")
    ax.set_ylabel("count")
    ax.set_title("phi_e histogram")
    ax.legend()

    fig.tight_layout()
    out = fig_dir / "m1_cgx_2d_iclamp_phi_e.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"\nfigure saved to {out}")


if __name__ == "__main__":
    main()
