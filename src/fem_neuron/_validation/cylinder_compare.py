"""Comparison harness: run the same passive-cylinder scenario on FEM and NEURON.

The two simulators consume slightly different parameter conventions
(NEURON's NMODL units vs. our SI internals), so this module owns a
single `CylinderScenario` dataclass and converts at the boundary. Each
runner returns a `SimResult` with aligned (t [s], x_um, V_m_xt [V])
arrays so the plotter can overlay them.

For M1 we run the *relaxation* case: spatially uniform initial V_m
above E_leak, no current injection, watch V_m(t) decay toward E_leak.
That's a sanity check on the recording machinery itself; spatial cable
validation comes next once we add an IClamp body source.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Avoid heavy imports at module load: dolfinx + cgx + neuron all sit behind
# function calls. Import inside `run_*`.


@dataclass(frozen=True)
class CylinderScenario:
    """Parameters defining one passive-cylinder simulation, in SI internals."""

    L_um: float = 200.0
    diam_um: float = 4.0  # diameter (NEURON convention); radius = diam/2
    Ra_ohm_cm: float = 100.0
    Rm_ohm_cm2: float = 10_000.0
    Cm_uF_cm2: float = 1.0
    e_leak_mV: float = -70.0
    v_init_mV: float = -70.0  # default: rest at E_leak, no relaxation
    t_stop_ms: float = 30.0
    dt_ms: float = 1.0
    sample_x_norm: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)

    # Current injection (NEURON IClamp analog). I_inj_nA == 0.0 disables it.
    # `inj_x_norm` is the normalized axial position of the injection (0 = z=-L/2,
    # 1 = z=+L/2); ±inj_extent_norm/2 around that defines the injection region.
    I_inj_nA: float = 0.0
    inj_x_norm: float = 0.0
    inj_extent_norm: float = 0.05  # 5% of cable length

    # FEM mesh resolution. n_axial defaults to L/10 (10 µm cells, matched to
    # NEURON's nseg=101 over 1000 µm). n_lateral controls how many cells span
    # the bounding-box cross-section; the cylinder of radius `radius_um`
    # spans about (radius / box_width) * n_lateral cells radially. Bumping
    # n_lateral reduces stair-step boundary artifact; cost is ~quadratic in
    # n_lateral for cross-section DOFs.
    n_axial_override: int | None = None
    n_lateral: int = 10

    # Solver choice. True (default) = MUMPS direct factorization — robust
    # but O(n^1.5) and memory-heavy. False = cgx's iterative path (GMRES +
    # hypre boomeramg by default), much better at scale but convergence
    # depends on the preconditioner.
    direct_solver: bool = True

    # ECS bounding-box thickness (µm) beyond the cylinder, in every direction.
    # Smaller = grounded outer wall is closer to the membrane → more current
    # shortcuts through ECS to ground without spreading axially → smaller V_m
    # response (less cable-like). Larger = closer to NEURON's V_e=0-at-membrane
    # assumption. None = default heuristic (max(10, 2*radius)).
    ecs_pad_um: float | None = None

    # Diagnostic: pin phi_e = 0 directly on the membrane facets (Dirichlet),
    # forcing NEURON's "V_e=0 at membrane" assumption. With this on, the FEM
    # ECS effectively becomes a one-way sink (current crossing the membrane
    # vanishes immediately), removing axial conduction in ECS. Used to test
    # whether the FEM-vs-cable V_m gap is fully explained by ECS axial
    # conduction.
    force_v_e_zero_at_membrane: bool = False

    # Membrane mechanism: "passive" (PassiveLeak via Cl), "hh" (cgx's
    # hand-written Hodgkin-Huxley with Na/K voltage-gated channels +
    # per-ion leak), "hh_generated" (M6 codegen output of NEURON's
    # `hh.mod`), or "custom" (any IonicModel subclass passed via
    # `custom_mechanism_class`). M2 is passive only; M3 onwards adds
    # hh; M6 onwards adds hh_generated/custom.
    mechanism: str = "passive"

    # When `mechanism == "custom"`, the IonicModel subclass(es) to
    # instantiate. Used by the shim to pass codegen-emitted classes
    # (e.g. M5/M&S channels) through `run_fem` without hard-coding
    # their names. `custom_mechanism_class` is the legacy single-class
    # form; `custom_mechanism_classes` is a list of (cls, kwargs)
    # tuples for the multi-mechanism-per-section case (M6.5+ HOC
    # ingest with `pas + hh + na + …` patterns). Set at most one.
    custom_mechanism_class: type | None = None
    custom_mechanism_classes: tuple[tuple[type, dict], ...] = ()

    # Extracellular V_e probe positions (µm), in the simulation frame:
    # the cylinder is centered at (0, 0, 0) with axis along z, spanning
    # [-L/2, +L/2]. Probes outside the ECS bounding box (-Bx..+Bx etc.,
    # where Bx = radius + ecs_pad) will land on the nearest in-mesh DOF.
    # Used for FEM-vs-LFPy V_e comparison.
    probe_positions_um: tuple[tuple[float, float, float], ...] = ()

    # Outer-wall BC mode (mutually exclusive — only one should be True):
    #   "dirichlet" : pin phi_e = 0 on the entire outer wall (default,
    #                 keeps original M1 behavior). With our cgx patch,
    #                 ECS ion concentrations are NOT pinned at the wall.
    #   "pin_ecs"   : pure Neumann at the wall + pin phi_e=0 at a single
    #                 mesh vertex for gauge. cgx's upstream-validated path.
    outer_wall_bc: str = "dirichlet"
    # Whether to also pin ECS ion concentrations at the wall (cgx's
    # original behavior). Only relevant for outer_wall_bc="dirichlet".
    # Default False (skip the concentration pins) per our 2026-04-26 fix.
    dirichlet_concentrations_at_wall: bool = False

    # Use the gmsh-based graded mesh instead of the structured uniform
    # box mesh. With graded=True, n_lateral / n_axial_override are
    # ignored; instead the size field grows from `graded_h_membrane_um`
    # at the membrane to `graded_h_outer_um` at the outer wall over a
    # distance of `graded_grade_distance_um` (default = ecs_pad_um).
    # When None, the runner falls back to ``fem_neuron.config.mesh.*`` so
    # process-global lever changes propagate without per-scenario plumbing.
    use_graded_mesh: bool = False
    graded_h_membrane_um: float | None = None
    graded_h_outer_um: float | None = None
    graded_grade_distance_um: float | None = None

    # Perf: see BranchedScenario for details. Reuse the LHS matrix
    # forever (passive only), or reassemble it every N steps.
    reuse_lhs_matrix: bool = False
    reassemble_lhs_every: int = 1
    # KSP convergence tolerance. cgx default 1e-8 is the floor for
    # KNP-EMI; do not relax (V_m = phi_i - phi_e differences swamp
    # loose absolute residuals). Field exposed for non-KNP-EMI use.
    ksp_rtol: float | None = None
    # KSP warm-start. cgx's default is True (each step's solve uses
    # the previous step's solution as initial guess). Setting False
    # disables it — useful for measuring how much warm-start helps,
    # not as a perf default. Default None = cgx's default.
    ksp_nonzero_initial_guess: bool | None = None

    # --- derived helpers ---
    @property
    def radius_um(self) -> float:
        return self.diam_um / 2.0

    @property
    def g_leak_S_per_m2(self) -> float:
        # R_m [Ω·cm²]^-1 → S/cm² → S/m² (× 1e4)
        return 1.0 / self.Rm_ohm_cm2 * 1e4

    @property
    def C_M_F_per_m2(self) -> float:
        # 1 µF/cm² = 0.01 F/m²
        return self.Cm_uF_cm2 * 1e-2

    @property
    def e_leak_V(self) -> float:
        return self.e_leak_mV * 1e-3

    @property
    def v_init_V(self) -> float:
        return self.v_init_mV * 1e-3

    @property
    def tau_m_s(self) -> float:
        return self.C_M_F_per_m2 / self.g_leak_S_per_m2

    @property
    def sample_x_um(self) -> np.ndarray:
        """Sample positions along the cylinder axis (z), microns."""
        return np.asarray(self.sample_x_norm) * self.L_um


@dataclass
class SimResult:
    """Aligned trace data from one simulator."""

    label: str
    t_s: np.ndarray              # shape (n_t,)
    x_um: np.ndarray             # shape (n_x,)
    V_m_xt_V: np.ndarray         # shape (n_x, n_t)
    extra: dict = field(default_factory=dict)


# =============================================================================
# FEM runner
# =============================================================================


def run_fem(scenario: CylinderScenario, work_dir: Path,
            slice_spec: dict | None = None) -> SimResult:
    """Run the FEM (cgx KNP-EMI) simulation, recording V_m at sample x positions."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    import yaml
    import dolfinx

    from fem_neuron.mesh import cylinder_to_xdmf
    from fem_neuron.mesh.cylinder import CylinderMeshSpec
    from fem_neuron.mechanisms import (
        PassiveLeak,
        apply_intracellular_current_injection,
    )

    from CGx.KNPEMI.KNPEMIx_problem import ProblemKNPEMI
    from CGx.KNPEMI.KNPEMIx_solver import SolverKNPEMI
    from fem_neuron.config import config as _fem_config

    # Mesh — pull defaults from config.mesh when scenario fields are None.
    ecs_pad = (
        scenario.ecs_pad_um if scenario.ecs_pad_um is not None
        else _fem_config.mesh.ecs_pad_um
    )
    h_membrane_um = (
        scenario.graded_h_membrane_um if scenario.graded_h_membrane_um is not None
        else _fem_config.mesh.h_membrane_um
    )
    h_outer_um = (
        scenario.graded_h_outer_um if scenario.graded_h_outer_um is not None
        else _fem_config.mesh.h_outer_um
    )
    grade_distance_um = (
        scenario.graded_grade_distance_um
        if scenario.graded_grade_distance_um is not None
        else _fem_config.mesh.grade_distance_um
    )
    mesh_stem = work_dir / "cyl"
    if scenario.use_graded_mesh:
        from fem_neuron.mesh.cylinder_graded import (
            GradedCylinderMeshSpec, cylinder_graded_to_xdmf,
        )
        spec = GradedCylinderMeshSpec(
            L_um=scenario.L_um,
            radius_um=scenario.radius_um,
            ecs_pad_um=ecs_pad,
            h_membrane_um=h_membrane_um,
            h_outer_um=h_outer_um,
            grade_distance_um=grade_distance_um,
        )
        print(f"[FEM mesh] graded: pad={ecs_pad}µm, "
              f"h={h_membrane_um}→{h_outer_um}µm")
        mesh_path = cylinder_graded_to_xdmf(spec, mesh_stem)
    else:
        n_axial = scenario.n_axial_override if scenario.n_axial_override else int(scenario.L_um / 10.0)
        spec = CylinderMeshSpec(
            L_um=scenario.L_um,
            radius_um=scenario.radius_um,
            ecs_pad_um=ecs_pad,
            n_axial=n_axial,
            n_lateral=scenario.n_lateral,
        )
        print(f"[FEM mesh] n_axial={n_axial}, n_lateral={scenario.n_lateral}, ecs_pad={ecs_pad}µm")
        mesh_path = cylinder_to_xdmf(spec, mesh_stem)

    # Time-stepping plan in seconds
    dt_s = scenario.dt_ms * 1e-3
    n_steps = int(round(scenario.t_stop_ms / scenario.dt_ms))

    if scenario.outer_wall_bc == "dirichlet":
        bc_kwargs = {
            "dirichlet_bcs": True,
            "dirichlet_concentrations_at_wall": scenario.dirichlet_concentrations_at_wall,
        }
    elif scenario.outer_wall_bc == "pin_ecs":
        bc_kwargs = {
            "dirichlet_bcs": False,
            "pin_ecs_potential": True,
        }
    else:
        raise ValueError(
            f"Unknown outer_wall_bc={scenario.outer_wall_bc!r}; "
            "expected 'dirichlet' or 'pin_ecs'."
        )

    cfg = {
        "problem_type": "KNP-EMI",
        "dt": dt_s,
        "time_steps": n_steps,
        "physical_constants": {"T": 300, "F": 96485, "R": 8.314},
        "C_M": scenario.C_M_F_per_m2,
        **bc_kwargs,
        "input_dir": "",
        "output_dir": str(work_dir / "out") + "/",
        "mesh_file": str(mesh_path),
        "cell_tag_file": str(mesh_path),
        "facet_tag_file": str(mesh_path),
        "tags": {"intra": [1], "extra": 2, "membrane": [4], "boundary": [3]},
        "ics_tags": [1],
        "ecs_tags": [2],
        "boundary_tags": [3],
        "membrane_tags": [4],
        "mesh_conversion_factor": 1e-6,
        "initial_conditions": {
            "phi_m": scenario.v_init_V,
            "Na_i": 12.0, "Na_e": 140.0,
            "K_i": 130.0, "K_e": 4.0,
            "Cl_i": 5.0, "Cl_e": 134.0,
            "n": 0.276, "m": 0.0379, "h": 0.688,
        },
        "stimulus": {
            "conductance": {"g_syn_bar": 0.0},
            "a_syn": 1.0, "T_stim": 1.0, "scale": False,
        },
        "solver": {
            "direct": (
                scenario.direct_solver if scenario.direct_solver
                else _fem_config.solver.direct_solver
            ),
            "output": {
                "save_xdmf": False, "save_cpoints": False,
                "save_pngs": False, "save_dat": False,
            },
        },
    }
    cfg_path = work_dir / "scenario.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    problem = ProblemKNPEMI(config_file=str(cfg_path))
    reuse_lhs = (
        scenario.reuse_lhs_matrix if scenario.reuse_lhs_matrix
        else _fem_config.solver.reuse_lhs_matrix
    )
    reasm_every = max(1, int(
        scenario.reassemble_lhs_every if scenario.reassemble_lhs_every != 1
        else _fem_config.solver.reassemble_lhs_every
    ))
    problem._reuse_lhs_matrix = bool(reuse_lhs)
    problem._reassemble_lhs_every = reasm_every
    if scenario.mechanism == "passive":
        # Zero cgx's per-ion leaks so PassiveLeak (Cl-only) is the entire membrane current.
        problem.g_Na_leak.value = 0.0
        problem.g_K_leak.value = 0.0
        problem.g_Cl_leak.value = 0.0
    elif scenario.mechanism == "hh":
        # Use cgx's HH defaults for g_Na_leak, g_K_leak, g_Cl_leak, g_Na_bar, g_K_bar.
        pass
    elif scenario.mechanism == "hh_generated":
        # M6: codegen-emitted HH. Keep cgx's per-ion leak defaults — even
        # though NEURON's hh.mod uses only the nonspecific `il`, zeroing
        # cgx's per-ion leaks here starves the FEM cell of resting Na
        # inward current and the AP fails to initiate from physiological
        # m/h/n initial values. The generated mech adds `il = gl*(v-el)`
        # on top via the Cl carrier; this slight over-counting is the
        # cleanest way to keep the cell firing on the M3 small mesh.
        # See M6 validation note in docs/results.md.
        pass
    elif scenario.mechanism == "custom":
        # M6.5+ generic codegen path — same leak-handling rationale as
        # hh_generated above.
        pass
    else:
        raise ValueError(f"Unknown mechanism: {scenario.mechanism!r}")
    if scenario.force_v_e_zero_at_membrane:
        # Patched cgx reads this attribute in setup_boundary_conditions, but
        # __init__ already ran setup_boundary_conditions before we got here.
        # Set the flag and re-run BC setup.
        problem.pin_phi_e_on_membrane = True
        problem.setup_boundary_conditions()

    problem.set_initial_conditions()

    # Optional current injection (IClamp analog) — must run BEFORE
    # setup_variational_form so the form picks up our Function reference for f_i.
    if scenario.I_inj_nA != 0.0:
        # Convert normalized-axial coords to mesh-coord (meters) range.
        z_center_m = (scenario.inj_x_norm - 0.5) * scenario.L_um * 1e-6
        half_extent_m = scenario.inj_extent_norm * scenario.L_um * 0.5 * 1e-6
        z_lo, z_hi = z_center_m - half_extent_m, z_center_m + half_extent_m

        def predicate(coords):
            return (coords[2] >= z_lo) & (coords[2] <= z_hi)

        diag = apply_intracellular_current_injection(
            problem,
            region_predicate=predicate,
            I_inj_nA=scenario.I_inj_nA,
        )
        print(
            f"[FEM IClamp] {diag['n_cells']} ICS cells in [{z_lo*1e6:.1f}, "
            f"{z_hi*1e6:.1f}] µm, V={diag['volume_m3']*1e18:.1f} µm³, "
            f"f_phi_i={diag['f_phi_i_value']:.3e}, "
            f"f_i_{diag['carrier_ion']}={diag['f_i_carrier_value']:.3e} (mol/(m³·s))"
        )

    if scenario.mechanism == "passive":
        leak = PassiveLeak(
            problem,
            g_leak=scenario.g_leak_S_per_m2,
            e_leak=scenario.e_leak_V,
            ion_name="Cl",
        )
        models = [leak]
    elif scenario.mechanism == "hh":
        from CGx.KNPEMI.KNPEMIx_ionic_model import HodgkinHuxley
        hh = HodgkinHuxley(problem, use_Rush_Larsen=True, time_steps_ODE=25)
        models = [hh]
    elif scenario.mechanism == "hh_generated":
        from fem_neuron.mechanisms._generated.hh import HhGenerated
        hh = HhGenerated(problem, time_steps_ODE=25)
        models = [hh]
    elif scenario.mechanism == "custom":
        if scenario.custom_mechanism_classes:
            # Multi-mechanism: instantiate each (class, kwargs) pair.
            # cgx already handles a list of IonicModel instances on the
            # same problem — they sum their per-ion contributions to
            # I_ch in `setup_variational_form`.
            models = [
                cls(problem, **kwargs)
                for cls, kwargs in scenario.custom_mechanism_classes
            ]
        elif scenario.custom_mechanism_class is not None:
            # Legacy single-class form (M6 hh_generated path).
            models = [scenario.custom_mechanism_class(problem, time_steps_ODE=25)]
        else:
            raise ValueError(
                "scenario.mechanism == 'custom' requires either "
                "`custom_mechanism_class` or `custom_mechanism_classes` to be set."
            )
    else:
        raise AssertionError(scenario.mechanism)
    problem.init_ionic_models(models)
    # cgx's `init_ionic_models` only sets `gating_variables = True` for
    # `HodgkinHuxley` instances by isinstance check; flip the flag on
    # for any IonicModel that exposes `update_gating_variables` (covers
    # M6 codegen-emitted classes).
    if any(hasattr(m, "update_gating_variables") for m in models):
        problem.gating_variables = True
    problem.setup_variational_form()
    problem.solver_config["view_ksp"] = False
    ksp_rtol = (
        scenario.ksp_rtol if scenario.ksp_rtol is not None
        else _fem_config.solver.ksp_rtol
    )
    problem.solver_config.setdefault("ksp_settings", {})["ksp_rtol"] = float(ksp_rtol)
    nzig = (
        scenario.ksp_nonzero_initial_guess
        if scenario.ksp_nonzero_initial_guess is not None
        else _fem_config.solver.ksp_nonzero_initial_guess
    )
    problem.solver_config.setdefault("ksp_settings", {})[
        "non_zero_init_guess"
    ] = bool(nzig)

    # Locate sample DOFs on the membrane closest to each (radius, 0, z_target).
    # sample_x_um is in cable coordinates [0, L_um] (NEURON convention: 0 = sec(0)),
    # but the FEM mesh has the cable centered at z=0. Convert before locating.
    sample_z_um_fem = scenario.sample_x_um - scenario.L_um / 2.0
    sample_dofs, owns_mask = _locate_membrane_dofs_along_axis(
        problem.phi_m_prev.function_space,
        problem,
        sample_z_um_fem,
        radius_um=scenario.radius_um,
    )

    # Optional V_e probe locations (3D positions in ECS, for LFPy comparison)
    probe_dofs: np.ndarray | None = None
    probe_xyz_actual_um: np.ndarray | None = None
    if scenario.probe_positions_um:
        probe_xyz_um = np.asarray(scenario.probe_positions_um, dtype=np.float64)
        probe_dofs, probe_xyz_actual_um = _locate_ecs_dofs_at_probes(
            problem, probe_xyz_um
        )

    slice_extractor = None
    if slice_spec is not None:
        from fem_neuron._validation.slice_movie import SliceExtractor
        slice_extractor = SliceExtractor(
            problem,
            plane=slice_spec["plane"],
            bbox_um=slice_spec["bbox_um"],
            grid_um=slice_spec.get("grid_um", 2.0),
            slice_thickness_um=slice_spec.get("slice_thickness_um", 5.0),
        )

    # Custom solver loop with per-step recording
    recorder = _PhiMRecorder(
        problem, sample_dofs, n_steps,
        probe_dofs=probe_dofs, slice_extractor=slice_extractor,
        owns_mask=owns_mask,
    )
    solver = _RecordingSolverKNPEMI(
        problem, solver_config=problem.solver_config, recorder=recorder
    )
    solver.solve()

    extra = {
        "phi_i_xt_V": recorder.phi_i_xt_V.copy(),
        "phi_e_xt_V": recorder.phi_e_xt_V.copy(),
        "c_i_xt": recorder.c_i_xt.copy(),
        "c_e_xt": recorder.c_e_xt.copy(),
        "c_i_avg_kt": recorder.c_i_avg.copy(),  # shape (n_ions, n_t), mol/m³
        "ion_names": list(recorder.ion_names),
        # Reproducibility — see BranchedScenario for rationale.
        "config_snapshot": _fem_config.snapshot(),
    }
    if scenario.probe_positions_um:
        extra["V_e_probe_xt_V"] = recorder.V_e_probe_xt_V.copy()
        extra["probe_positions_um_requested"] = np.asarray(scenario.probe_positions_um)
        extra["probe_positions_um_actual"] = probe_xyz_actual_um  # snapped-to-DOF locations
    if slice_extractor is not None:
        extra["slice_snapshots"] = recorder.slice_snapshots
        extra["slice_extractor"] = slice_extractor
    return SimResult(
        label="FEM",
        t_s=recorder.t_s.copy(),
        x_um=scenario.sample_x_um.copy(),
        V_m_xt_V=recorder.v_m_xt_V.copy(),
        extra=extra,
    )


def _locate_membrane_dofs_along_axis(
    function_space,
    problem,
    z_um: np.ndarray,
    radius_um: float,
):
    """Find one DOF on the membrane facets nearest each target z (microns).

    Returns (sample_dofs, owns_mask). MPI-aware:
      - Each rank picks its closest LOCALLY-OWNED membrane DOF.
      - MPI Allreduce(MINLOC) decides which rank wins for each sample
        (the one with the smallest distance globally).
      - Only the winning rank's `owns_mask[i]` is True; others False.
      - `sample_dofs[i]` is meaningful only on the owning rank.

    The recorder must mask non-owned entries when reading V_m and
    MPI-reduce(SUM) the final v_m_xt_V to combine across ranks.
    """
    import dolfinx
    from mpi4py import MPI
    mesh = problem.mesh
    fdim = mesh.topology.dim - 1
    membrane_facets = problem.boundaries.indices[problem.boundaries.values == 4]
    membrane_dofs = dolfinx.fem.locate_dofs_topological(
        function_space, fdim, membrane_facets
    )
    # Filter to LOCALLY-OWNED DOFs (drop ghosts owned by other ranks).
    n_local = function_space.dofmap.index_map.size_local
    bs = function_space.dofmap.index_map_bs
    owned_mask_full = membrane_dofs < (n_local * bs)
    owned_membrane_dofs = membrane_dofs[owned_mask_full]
    dof_coords = function_space.tabulate_dof_coordinates()  # in meters
    owned_coords = dof_coords[owned_membrane_dofs]

    z_m_targets = z_um * 1e-6
    r_m = radius_um * 1e-6
    n_samples = len(z_um)
    comm = mesh.comm
    rank = comm.rank

    # For each sample: local closest distance + DOF among owned dofs.
    local_d2 = np.full(n_samples, np.inf, dtype=np.float64)
    local_dof = np.full(n_samples, -1, dtype=np.int64)
    if owned_coords.shape[0] > 0:
        for i, z_target_m in enumerate(z_m_targets):
            dx = owned_coords[:, 0] - r_m
            dy = owned_coords[:, 1] - 0.0
            dz = owned_coords[:, 2] - z_target_m
            d2 = dx * dx + dy * dy + dz * dz
            best = int(np.argmin(d2))
            local_d2[i] = float(d2[best])
            local_dof[i] = int(owned_membrane_dofs[best])

    # MPI Allreduce(MIN) on distance — everyone knows the global min.
    # Then each rank checks if its local distance matches; the one whose
    # rank index is smallest wins on ties (Allreduce(MIN) on (rank+1) of
    # the matchers, with non-matchers contributing INT_MAX).
    global_min_d2 = np.empty(n_samples, dtype=np.float64)
    comm.Allreduce(local_d2, global_min_d2, op=MPI.MIN)
    int_max = np.iinfo(np.int32).max
    candidate_rank = np.where(
        local_d2 <= global_min_d2 + 1e-30,   # match within tiny tol
        np.int32(rank),
        np.int32(int_max),
    )
    winning_rank = np.empty(n_samples, dtype=np.int32)
    comm.Allreduce(candidate_rank, winning_rank, op=MPI.MIN)
    owns_mask = (winning_rank == rank)

    sample_dofs = np.where(owns_mask, local_dof, -1).astype(np.int64)
    return sample_dofs, owns_mask


def _locate_ecs_dofs_at_probes(
    problem,
    probe_xyz_um: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Find ECS-INTERIOR phi_e DOFs nearest each (x,y,z) probe (microns).

    Restricted to DOFs that sit on ECS-tagged cells AND are not on
    membrane facets. Reading `wh[1][N_ions].x.array` at any other DOF
    is unsafe: cgx's underlying Function is on the full mesh, with
    multiphenicsx restriction meaning ICS-side DOFs hold stale/
    uninitialized values (typically 0) and membrane DOFs hold the
    membrane-side phi_e — which is much larger than the ECS bulk and
    pollutes nearest-neighbour lookups close to the cell.

    Returns (probe_dofs, probe_xyz_actual_um).
    """
    import dolfinx
    phi_e_func = problem.wh[1][problem.N_ions]
    fs = phi_e_func.function_space
    mesh = problem.mesh
    tdim = mesh.topology.dim
    fdim = tdim - 1

    # All DOFs on ECS-tagged cells (tag 2).
    ecs_cells = problem.subdomains.indices[problem.subdomains.values == 2]
    ecs_dofs = dolfinx.fem.locate_dofs_topological(fs, tdim, ecs_cells)

    # Exclude DOFs on membrane facets (tag 4) — those hold the membrane-side
    # phi_e which is well-defined but discontinuous with bulk ECS.
    membrane_facets = problem.boundaries.indices[problem.boundaries.values == 4]
    membrane_dofs = dolfinx.fem.locate_dofs_topological(fs, fdim, membrane_facets)
    ecs_only_dofs = np.setdiff1d(ecs_dofs, membrane_dofs)

    dof_coords_m = fs.tabulate_dof_coordinates()  # in meters
    candidate_coords = dof_coords_m[ecs_only_dofs]

    probe_xyz_m = probe_xyz_um * 1e-6
    n_probes = probe_xyz_um.shape[0]
    dofs = np.zeros(n_probes, dtype=np.int32)
    actual_um = np.zeros((n_probes, 3), dtype=np.float64)
    for i in range(n_probes):
        d2 = np.sum((candidate_coords - probe_xyz_m[i]) ** 2, axis=1)
        best_local = int(np.argmin(d2))
        dofs[i] = int(ecs_only_dofs[best_local])
        actual_um[i] = candidate_coords[best_local] * 1e6
    return dofs, actual_um


class _PhiMRecorder:
    """Stores phi_m_prev, phi_i, phi_e, plus per-ion ICS/ECS concentrations
    at sample_dofs each timestep.

    The concentration recording lets us quantify dQ/dt = F * Σ z_k d<c_k>/dt
    integrated over ICS — the rate at which the bulk is "absorbing" charge
    into concentration changes, vs flowing out through the membrane.
    """

    def __init__(self, problem, sample_dofs: np.ndarray, n_steps: int,
                 probe_dofs: np.ndarray | None = None,
                 slice_extractor=None,
                 owns_mask: np.ndarray | None = None,
                 partial_trace_path: Path | None = None):
        self.problem = problem
        self.sample_dofs = sample_dofs
        self.probe_dofs = probe_dofs if probe_dofs is not None else np.zeros(0, dtype=np.int32)
        self.slice_extractor = slice_extractor
        self.slice_snapshots: list = [] if slice_extractor is not None else []
        self.n_steps = n_steps
        # Optional periodic-trace path. When set + solver.partial_trace_every_steps > 0
        # the solver calls flush_partial() every N steps so callers can
        # peek at V_m shape mid-run.
        self.partial_trace_path = partial_trace_path
        n_x = len(sample_dofs)
        n_p = len(self.probe_dofs)
        # MPI: owns_mask[i] is True iff this rank owns sample_dofs[i].
        # Non-owned entries are written as 0 each step; final v_m_xt_V
        # is MPI Allreduce(SUM)'d after the solve loop. Default (no MPI
        # context, single rank) → all owned.
        if owns_mask is None:
            owns_mask = np.ones(n_x, dtype=bool)
        self.owns_mask = owns_mask
        # +1 to include t=0 initial condition
        self.t_s = np.zeros(n_steps + 1, dtype=np.float64)
        self.v_m_xt_V = np.zeros((n_x, n_steps + 1), dtype=np.float64)
        self.phi_i_xt_V = np.zeros((n_x, n_steps + 1), dtype=np.float64)
        self.phi_e_xt_V = np.zeros((n_x, n_steps + 1), dtype=np.float64)
        # V_e at user-supplied 3D probes in the ECS (for LFPy comparison)
        self.V_e_probe_xt_V = np.zeros((n_p, n_steps + 1), dtype=np.float64)
        # Per-ion concentrations (mol/m^3) at sample_dofs, ICS and ECS sides
        self.n_ions = problem.N_ions
        self.ion_names = [ion["name"] for ion in problem.ion_list]
        self.c_i_xt = np.zeros((self.n_ions, n_x, n_steps + 1), dtype=np.float64)
        self.c_e_xt = np.zeros((self.n_ions, n_x, n_steps + 1), dtype=np.float64)
        # Volume-averaged ICS concentrations (computed via UFL integral) per timestep
        self.c_i_avg = np.zeros((self.n_ions, n_steps + 1), dtype=np.float64)
        # Per-codegen-mech channel state at sample_dofs. Discovered lazily
        # at first _record (after init_ionic_models has populated p._<*>).
        # Each is (n_x, n_steps+1) float64. Names follow ``p`` attribute
        # patterns: ``_<suffix>_<state>`` for gates (e.g. _na_m, _kv_n)
        # and ``_<species>`` for stored ASSIGNED currents (e.g. _ina, _ica).
        self._mech_state_keys: list[str] = []
        self._mech_state_xt: dict[str, np.ndarray] = {}
        self._cache_avg_forms()
        self._step_idx = 0
        self._record(t_s=0.0)

    def _cache_avg_forms(self):
        """Pre-compile UFL forms for ⟨c_k⟩_ICS = (∫_ICS c_k dx) / V_ICS."""
        import dolfinx.fem
        import ufl
        p = self.problem
        # ICS volume measure tagged 1; rely on cgx's existing self.dx
        # (built from subdomains) so we get the right ICS subdomain.
        dxi = p.dx(p.intra_tags) if not isinstance(p.intra_tags, int) else p.dx(p.intra_tags)
        self._dxi = dxi
        self._vol_ics_form = dolfinx.fem.form(1.0 * dxi)
        self._c_avg_forms = []
        for k in range(self.n_ions):
            f = dolfinx.fem.form(p.wh[0][k] * dxi)
            self._c_avg_forms.append(f)

    def _record(self, t_s: float):
        import dolfinx.fem
        p = self.problem
        self.t_s[self._step_idx] = t_s
        # Read at sample_dofs but mask non-owned (sentinel -1) entries.
        # Use sample_dofs.clip(0) so non-owned reads land at index 0 and
        # are then zeroed by the mask.
        si = self._step_idx
        safe = self.sample_dofs.clip(min=0)
        self.v_m_xt_V[:, si] = p.phi_m_prev.x.array[safe] * self.owns_mask
        self.phi_i_xt_V[:, si] = p.wh[0][p.N_ions].x.array[safe] * self.owns_mask
        self.phi_e_xt_V[:, si] = p.wh[1][p.N_ions].x.array[safe] * self.owns_mask
        if len(self.probe_dofs) > 0:
            self.V_e_probe_xt_V[:, si] = (
                p.wh[1][p.N_ions].x.array[self.probe_dofs]
            )
        for k in range(self.n_ions):
            self.c_i_xt[k, :, si] = p.wh[0][k].x.array[safe] * self.owns_mask
            self.c_e_xt[k, :, si] = p.wh[1][k].x.array[safe] * self.owns_mask
        # Volume-averaged ICS concentrations
        v_ics = float(dolfinx.fem.assemble_scalar(self._vol_ics_form))
        for k in range(self.n_ions):
            integrated = float(dolfinx.fem.assemble_scalar(self._c_avg_forms[k]))
            self.c_i_avg[k, self._step_idx] = integrated / v_ics if v_ics > 0 else 0.0
        # Codegen-mech state at sample_dofs (gates + assigned currents).
        # Discovered the first time we see a ``p._<name>`` attribute that
        # looks like a state Function or per-DOF numpy array.
        self._record_mech_state(safe)
        if self.slice_extractor is not None:
            self.slice_snapshots.append(self.slice_extractor.eval_snapshot(t_s))
        self._step_idx += 1

    _MECH_STATE_PREFIXES = ("_na_", "_kv_", "_km_", "_ca_", "_kca_", "_cad_")
    _MECH_CURRENT_NAMES = ("_ina", "_ik", "_ica", "_icl")

    def _record_mech_state(self, safe: np.ndarray) -> None:
        """Sample codegen-mech state Functions and ASSIGNED currents at
        sample_dofs each timestep. Lazy discovery — at first call, scan
        ``p`` for matching attributes and allocate buffers.
        """
        p = self.problem
        if not self._mech_state_keys:
            for name in dir(p):
                if not name.startswith("_"):
                    continue
                if name in self._MECH_CURRENT_NAMES:
                    self._mech_state_keys.append(name)
                    continue
                if any(name.startswith(pfx) for pfx in self._MECH_STATE_PREFIXES):
                    val = getattr(p, name, None)
                    if hasattr(val, "x") and hasattr(val.x, "array"):
                        self._mech_state_keys.append(name)
            n_x = len(safe)
            for k in self._mech_state_keys:
                self._mech_state_xt[k] = np.zeros(
                    (n_x, self.n_steps + 1), dtype=np.float64,
                )
        for name in self._mech_state_keys:
            val = getattr(p, name, None)
            if val is None:
                continue
            arr = val.x.array if hasattr(val, "x") else val
            try:
                self._mech_state_xt[name][:, self._step_idx] = (
                    np.asarray(arr)[safe] * self.owns_mask
                )
            except Exception:
                # Mismatched shape or array still uninitialised — leave
                # row as zeros and try again next step.
                pass

    def __call__(self, step_i: int, t_s: float):
        self._record(t_s)

    def flush_partial(self) -> None:
        """Write a partial-trace npz with V_m + t up to the current step.

        Lets long-running runs be inspected mid-simulation. The file is
        overwritten on each call. Atomic via tmp-then-rename so a
        concurrent reader never sees a partial write.
        """
        if self.partial_trace_path is None:
            return
        si = self._step_idx  # number of records written so far
        # np.savez auto-appends ".npz" to string paths but NOT to file
        # handles, so we open a file handle to a sibling tmp file and
        # rename on close. Without the handle we'd end up writing to
        # ``foo.npz.tmp.npz`` and then trying to rename a nonexistent
        # ``foo.npz.tmp``.
        tmp = self.partial_trace_path.parent / (
            self.partial_trace_path.name + ".tmp"
        )
        with open(tmp, "wb") as fh:
            np.savez(fh,
                     t_ms=self.t_s[:si] * 1e3,
                     v_mV=self.v_m_xt_V[0, :si] * 1e3,
                     v_m_xt_V=self.v_m_xt_V[:, :si],
                     step=si,
                     n_steps_total=self.n_steps)
        tmp.replace(self.partial_trace_path)


class _RecordingSolverKNPEMI:
    """Wraps SolverKNPEMI to add a per-step callback after phi_m_prev is updated.

    We don't rewrite cgx's solve() — too much state. Instead, we run cgx's
    solver one step at a time by setting time_steps=1 on a copy of the
    solver config, calling solve() once for setup + one step, then advancing
    manually. Actually cgx's setup_solver creates fresh matrices on each
    solve() call, which would lose state. So we monkey-patch the loop:
    set time_steps=1, then loop ourselves, calling the same internal methods
    cgx's solve does for steps 2..N.

    Simpler approach used here: don't try to be clever — just import and
    *reimplement* the solver loop body here, calling the recorder between
    each step. This ties us to cgx's internal API (assemble, ksp.solve,
    extract sub-components, update phi_m_prev), but those are the methods
    we'd use anyway if we were writing our own driver.
    """

    def __init__(self, problem, solver_config, recorder: _PhiMRecorder):
        from CGx.KNPEMI.KNPEMIx_solver import SolverKNPEMI
        # Build the underlying solver but tell it to do zero steps so its own
        # solve() returns immediately after setup.
        self._inner = SolverKNPEMI(problem, solver_config=solver_config)
        self.recorder = recorder

    def solve(self):
        from mpi4py import MPI
        from petsc4py import PETSc
        import dolfinx as dfx
        import multiphenicsx.fem.petsc as mpx_petsc
        from CGx.KNPEMI.KNPEMIx_ionic_model import HodgkinHuxley

        s = self._inner
        p = s.problem
        wh = p.wh
        dofmaps = [V.dofmap for V in p.V_list]
        functions = [*wh[0], *wh[1]]

        # one-time setup (mirrors lines 351-362 of cgx solve())
        s.setup_solver()
        if not s.direct_solver and s.use_P_mat:
            p.setup_preconditioner(s.use_block_Jacobi)
            s.assemble_preconditioner()

        n_steps = self.recorder.n_steps
        dt = p.dt
        t = p.t

        # Progress reporter: print at start, ~10 times during, and at end.
        # Includes step/total, sim time, wall-time elapsed, ETA, and the
        # current V_m at the first sample DOF (proxy for "is it doing
        # something physical"). Stdout is flushed so it shows up promptly
        # even when piped through `tail`.
        import time, sys
        # ~40 progress prints per run; tracks both short (800-step) and
        # long (4000+-step) sweeps without spam.
        progress_stride = max(1, n_steps // 40)
        # Anchor ETA calculations to wall time after step 1 finishes,
        # since step 1 includes MUMPS factor + setup which would
        # otherwise drag the per-step rate way down for the first few
        # progress prints.
        post_step1_t0: float | None = None
        wall_t0 = time.time()
        print(f"[FEM] solve loop: {n_steps} timesteps × dt={float(dt.value)*1e3:.3g} ms "
              f"= {n_steps * float(dt.value)*1e3:.3g} ms total simulated", flush=True)

        for i in range(1, n_steps + 1):
            t.value += float(dt.value)

            # Honor IClamp delay/dur — toggle source values based on t.
            from fem_neuron.mechanisms.iclamp_neumann import apply_iclamp_schedules
            from fem_neuron.mechanisms.current_injection import (
                apply_bulk_source_schedules,
            )
            apply_iclamp_schedules(self.recorder.problem, float(t.value))
            apply_bulk_source_schedules(self.recorder.problem, float(t.value))

            if i == 1:
                if s.direct_solver:
                    s.ksp.setOperators(s.A)
                    if not p.dirichlet_bcs and not p.pin_ecs_potential:
                        s.ksp.getPC().setFactorSetUpSolverType()
                        s.ksp.getPC().getFactorMatrix().setMumpsIcntl(icntl=24, ival=1)
                        s.ksp.getPC().getFactorMatrix().setMumpsIcntl(icntl=25, ival=0)
                else:
                    if s.use_P_mat:
                        s.ksp.setOperators(s.A, s.P_)
                    else:
                        s.ksp.setOperators(s.A)
                    s.ksp.setUp()

            t_assemble_0 = time.time()
            # Periodic LHS-matrix reassembly. cgx's bilinear form has
            # time-varying coefficients (Nernst-Planck flux involves
            # c_prev), but concentrations evolve slowly relative to dt
            # for our scenarios — so reassembling every N steps with
            # N > 1 saves a lot of work. The RHS vector still depends
            # on phi_m_prev (and gating variables for HH) and must be
            # rebuilt every step.
            prob = self.recorder.problem
            reuse_forever = bool(getattr(prob, "_reuse_lhs_matrix", False))
            reasm_every = int(getattr(prob, "_reassemble_lhs_every", 1))

            # Picard fixed-point coupling between PDE solve and gate
            # updates. cgx's legacy splitting (max_picard=0) updates
            # gates from V_n then solves PDE for V_{n+1}, leaving a
            # 1-step lag that drives dt-frequency ringing on stiff HH
            # dynamics. With max_picard >= 1, we snapshot all
            # time-evolving state at step start (gates, ion
            # concentrations, phi_m_prev) and loop:
            #   restore state -> set phi_m_prev = V_estimate ->
            #   update gates -> restore phi_m_prev to V_n ->
            #   assemble + solve -> compute new V_estimate ->
            #   check convergence.
            #
            # IMPORTANT: cgx's variational form uses ``self.wh[0]``
            # and ``self.wh[1]`` as both "previous timestep solution"
            # AND "current solution being solved for" (the same
            # Function objects). After a solve, those Functions hold
            # c_{n+1}; without snapshotting/restoring, the next Picard
            # iteration treats c_{n+1}^(k-1) as c_n and advances by
            # another dt. Same trap applies to phi_m_prev for V_m.
            from fem_neuron.config import config as _fem_cfg
            picard_max = max(0, int(_fem_cfg.solver.picard_max_iters))
            picard_tol_V = float(_fem_cfg.solver.picard_tol_mV) * 1e-3

            gate_snapshot: dict = {}
            wh_snapshot: list = []
            phi_m_prev_n: np.ndarray | None = None
            if picard_max >= 1:
                import dolfinx.fem as _dfx_fem
                # Gate-state Functions (m/h/n + codegen _<mech>_<state>)
                for _attr_name, _attr_val in list(vars(p).items()):
                    if not isinstance(_attr_val, _dfx_fem.Function):
                        continue
                    if _attr_name in ("m", "h", "n"):
                        gate_snapshot[_attr_name] = _attr_val.x.array.copy()
                    elif _attr_name.startswith("_") and (
                        "_m" in _attr_name or "_h" in _attr_name
                        or "_n" in _attr_name or "_ca" in _attr_name
                    ):
                        if any(_attr_name.endswith(s) for s in (
                            "_ena", "_ek", "_eca", "_ina", "_ik", "_ica",
                        )):
                            continue
                        gate_snapshot[_attr_name] = _attr_val.x.array.copy()
                # Solution functions (concentrations + phi_i, phi_e).
                # functions = [*wh[0], *wh[1]] (ICS first, then ECS).
                wh_snapshot = [fn.x.array.copy() for fn in functions]
                # phi_m_prev (= V_n at step start).
                phi_m_prev_n = p.phi_m_prev.x.array.copy()

            n_iters_total = 0
            # Latest V_{n+1}^(k) estimate; on iter 0 starts from V_n
            # (since gates need SOMETHING to read on the first pass).
            V_estimate = phi_m_prev_n.copy() if phi_m_prev_n is not None \
                         else p.phi_m_prev.x.array.copy()
            picard_converged_iter = 0

            for picard_k in range(max(1, picard_max + 1)):
                if picard_max >= 1:
                    # Restore all time-evolving state to step-start
                    # values BEFORE updating gates / assembling.
                    if picard_k > 0:
                        for _name, _arr in gate_snapshot.items():
                            getattr(p, _name).x.array[:] = _arr
                            getattr(p, _name).x.scatter_forward()
                        for fn, snap_arr in zip(functions, wh_snapshot):
                            fn.x.array[:] = snap_arr
                            fn.x.scatter_forward()
                    # Temporarily set phi_m_prev to the latest V
                    # estimate so the gate update sees V_{n+1}^(k-1)
                    # (or V_n on iter 0). The codegen + HH gate
                    # updates read p.phi_m_prev.x.array.
                    p.phi_m_prev.x.array[:] = V_estimate
                    p.phi_m_prev.x.scatter_forward()

                if p.gating_variables:
                    for model in p.ionic_models:
                        # Duck-typed so codegen-emitted IonicModel subclasses
                        # (e.g. HhGenerated) get their gating updates too.
                        if hasattr(model, "update_t_mod"):
                            model.update_t_mod()
                        if hasattr(model, "update_gating_variables"):
                            model.update_gating_variables()

                if picard_max >= 1:
                    # Restore phi_m_prev to V_n for the variational
                    # form. cgx's form uses phi_m_prev for both
                    # (a) the time-derivative previous V (must be V_n)
                    # (b) the membrane current explicit term.
                    # Setting it to V_n keeps role (a) correct;
                    # the membrane current then uses V_n explicitly,
                    # which is the same as no-Picard but coupled to
                    # the new gates. Convergence comes from gates
                    # tracking V_{n+1}^(k-1) iteratively.
                    p.phi_m_prev.x.array[:] = phi_m_prev_n
                    p.phi_m_prev.x.scatter_forward()

                # During Picard iterations the RHS depends on the new
                # gates+phi_m_prev; the LHS depends on gate-derived
                # conductances too, so reassemble both. Outside Picard
                # (k=0 only), respect the LHS-stride policy.
                if picard_max >= 1 and picard_k > 0:
                    s.assemble()
                else:
                    if reuse_forever and i > 1:
                        lhs_now = False
                    elif reasm_every > 1:
                        lhs_now = (i == 1) or (i % reasm_every == 1)
                    else:
                        lhs_now = True
                    if lhs_now:
                        s.assemble()
                    else:
                        with s.b.localForm() as loc: loc.set(0.0)
                        import multiphenicsx.fem.petsc as _mpx
                        _mpx.assemble_vector_block(
                            s.b, prob.L, prob.a,
                            bcs=prob.bcs, restriction=prob.restriction,
                        )

                if i == 1 and picard_k == 0 and not p.dirichlet_bcs and not p.pin_ecs_potential:
                    s.create_and_set_nullspace()
                t_solve_0 = time.time()

                s.ksp.solve(s.b, s.x)
                s.x.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
                n_iters_total += s.ksp.getIterationNumber()
                t_post_0 = time.time()

                with mpx_petsc.BlockVecSubVectorWrapper(s.x, dofmaps, p.restriction) as wrap:
                    for w_loc, fn in zip(wrap, functions):
                        with fn.x.petsc_vec.localForm() as fn_local:
                            fn_local[:] = w_loc
                for fn in functions:
                    fn.x.scatter_forward()

                with wh[0][p.N_ions].x.petsc_vec.localForm() as phi_i_loc, \
                     wh[1][p.N_ions].x.petsc_vec.localForm() as phi_e_loc, \
                     p.phi_m_prev.x.petsc_vec.localForm() as phi_m_loc:
                    phi_m_loc[:] = phi_i_loc - phi_e_loc
                p.phi_m_prev.x.scatter_forward()

                # Picard convergence check + V_estimate update.
                # delta = ||V_{n+1}^(k) - V_{n+1}^(k-1)||; on k=0 we
                # compare to V_n (always large during a stim onset),
                # so we never accept k=0 as converged.
                if picard_max >= 1:
                    V_new = p.phi_m_prev.x.array.copy()
                    delta = float(np.max(np.abs(V_new - V_estimate)))
                    if i <= 2 or i % 25 == 0:
                        print(f"[Picard] step={i} k={picard_k} "
                              f"delta_V_max={delta*1e3:.6f} mV  "
                              f"V_m[0]={float(V_new[0])*1e3:+.3f} mV",
                              flush=True)
                    V_estimate = V_new
                    if picard_k > 0 and delta < picard_tol_V:
                        picard_converged_iter = picard_k
                        break
                else:
                    break  # legacy single-pass

            n_iters = n_iters_total
            t_record_0 = time.time()

            self.recorder(step_i=i, t_s=float(t.value))

            # Periodic partial-trace flush — lets long runs be peeked
            # mid-simulation. Stride from config.solver; 0 = off.
            from fem_neuron.config import config as _flush_cfg
            _flush_every = int(_flush_cfg.solver.partial_trace_every_steps)
            if _flush_every > 0 and (i % _flush_every == 0 or i == n_steps):
                self.recorder.flush_partial()
            t_step_end = time.time()
            # Accumulate timing across all steps so the per-step report
            # in this driver can show the breakdown.
            if not hasattr(self, "_phase_times"):
                self._phase_times = {
                    "assemble": 0.0, "solve": 0.0, "post": 0.0, "record": 0.0,
                    "ksp_iters_total": 0, "n_steps": 0,
                }
            self._phase_times["assemble"] += t_solve_0 - t_assemble_0
            self._phase_times["solve"] += t_post_0 - t_solve_0
            self._phase_times["post"] += t_record_0 - t_post_0
            self._phase_times["record"] += t_step_end - t_record_0
            self._phase_times["ksp_iters_total"] += n_iters
            self._phase_times["n_steps"] += 1
            if i == 1:
                post_step1_t0 = time.time()

            if i == 1 or i % progress_stride == 0 or i == n_steps:
                wall_dt = time.time() - wall_t0
                # Step 1 includes the MUMPS factor / setup overhead which
                # massively skews per-step rate. Once we have at least
                # one post-factor step, anchor the rate calculation to
                # *after* step 1 so ETA reflects steady-state pace.
                if i > 1 and post_step1_t0 is not None:
                    wall_post1 = time.time() - post_step1_t0
                    rate = (i - 1) / wall_post1 if wall_post1 > 0 else 0.0
                else:
                    rate = i / wall_dt if wall_dt > 0 else 0.0
                eta = (n_steps - i) / rate if rate > 0 else float("inf")
                if self.recorder.v_m_xt_V.shape[0] > 0:
                    v_m_str = (
                        f"V_m[0]={self.recorder.v_m_xt_V[0, self.recorder._step_idx - 1]*1e3:+7.3f} mV"
                    )
                else:
                    v_m_str = "V_m=(no sample DOFs)"
                print(
                    f"[FEM] step {i:>5d}/{n_steps}  "
                    f"({100*i/n_steps:5.1f}%)  "
                    f"sim_t={float(t.value)*1e3:7.2f} ms  "
                    f"wall={wall_dt:6.1f}s  "
                    f"rate={rate:5.2f} step/s  "
                    f"ETA={eta:6.0f}s  "
                    f"{v_m_str}",
                    flush=True,
                )

        # MPI: gather sample-position arrays across ranks. Each rank
        # has zeros at samples it doesn't own (per owns_mask). Sum
        # across ranks to get the full V_m_xt_V on every rank.
        from mpi4py import MPI
        comm = self.recorder.problem.mesh.comm
        if comm.size > 1:
            for arr in (
                self.recorder.v_m_xt_V,
                self.recorder.phi_i_xt_V,
                self.recorder.phi_e_xt_V,
                self.recorder.c_i_xt,
                self.recorder.c_e_xt,
            ):
                comm.Allreduce(MPI.IN_PLACE, arr, op=MPI.SUM)

        # End-of-solve phase breakdown.
        if hasattr(self, "_phase_times"):
            pt = self._phase_times
            n = pt["n_steps"]
            total = pt["assemble"] + pt["solve"] + pt["post"] + pt["record"]
            if n > 0 and total > 0:
                print(
                    f"[FEM] phase breakdown over {n} steps "
                    f"(per-step avg / total / fraction):\n"
                    f"  assemble: {pt['assemble']/n:6.3f}s  "
                    f"{pt['assemble']:7.2f}s  ({100*pt['assemble']/total:4.1f}%)\n"
                    f"  ksp_solve:{pt['solve']/n:6.3f}s  "
                    f"{pt['solve']:7.2f}s  ({100*pt['solve']/total:4.1f}%)\n"
                    f"  post-fcn: {pt['post']/n:6.3f}s  "
                    f"{pt['post']:7.2f}s  ({100*pt['post']/total:4.1f}%)\n"
                    f"  recorder: {pt['record']/n:6.3f}s  "
                    f"{pt['record']:7.2f}s  ({100*pt['record']/total:4.1f}%)\n"
                    f"  ksp avg iters: {pt['ksp_iters_total']/n:.1f}",
                    flush=True,
                )


# =============================================================================
# NEURON runner
# =============================================================================


def run_neuron(scenario: CylinderScenario, record_imem: bool = False) -> SimResult:
    """Run the equivalent NEURON cable simulation.

    If `record_imem=True`, also captures per-segment transmembrane current
    (using NEURON's fast_imem) so the result can be fed through the line-
    source approximation. The recording is returned in `result.extra["imem_recording"]`.
    """
    return _run_neuron_full_init(scenario, record_imem=record_imem)


def _run_neuron_full_init(scenario: CylinderScenario, record_imem: bool = False) -> SimResult:
    """NEURON run that initializes V at v_init (not e_pas) and records V at sample positions.

    Optionally attaches an IClamp at `inj_x_norm` if `I_inj_nA != 0`.
    With record_imem=True, also captures per-segment transmembrane current
    via NEURON's fast_imem facility for downstream line-source V_e analysis.
    """
    from neuron import h

    h.load_file("stdrun.hoc")

    sec = h.Section(name="cyl")
    sec.L = scenario.L_um
    sec.diam = scenario.diam_um
    sec.nseg = 101
    sec.Ra = scenario.Ra_ohm_cm
    sec.cm = scenario.Cm_uF_cm2
    # Place the cable along z from -L/2 to +L/2 so segment endpoints used
    # for line-source V_e match the FEM mesh convention.
    h.pt3dclear(sec=sec)
    h.pt3dadd(0.0, 0.0, -scenario.L_um / 2.0, scenario.diam_um, sec=sec)
    h.pt3dadd(0.0, 0.0, +scenario.L_um / 2.0, scenario.diam_um, sec=sec)
    if scenario.mechanism == "passive":
        sec.insert("pas")
        for seg in sec:
            seg.pas.g = 1.0 / scenario.Rm_ohm_cm2
            seg.pas.e = scenario.e_leak_mV
    elif scenario.mechanism in ("hh", "hh_generated"):
        sec.insert("hh")
        # NEURON's HH defaults: g_Na = 0.12 S/cm², g_K = 0.036 S/cm², g_L = 0.0003 S/cm²
        # E_Na = 50, E_K = -77, E_L = -54.3 mV.
        # cgx's HH uses Nernst potentials computed from initial concentrations
        # (Na_i=12, Na_e=140 → E_Na ≈ +64 mV; K_i=130, K_e=4 → E_K ≈ -90 mV).
        # Override NEURON's ena/ek per-section to match cgx for apples-to-apples
        # AP shape comparison. Same override applies to "hh_generated" — the
        # FEM solve still uses cgx Nernst E values internally.
        for seg in sec:
            seg.ena = 64.0   # cgx Nernst E_Na (mV) at default concentrations
            seg.ek = -90.0   # cgx Nernst E_K (mV)
    elif scenario.mechanism == "custom":
        raise NotImplementedError(
            "run_neuron(scenario) for mechanism='custom' is not yet "
            "implemented — requires `nrnivmodl`-compiling the source "
            ".mod into NEURON, separate from the codegen pipeline. "
            "For an FEM-only sweep, use run_fem(scenario) directly; "
            "this path is the next slice of M6.5."
        )
    else:
        raise ValueError(f"Unknown mechanism: {scenario.mechanism!r}")

    iclamp = None
    if scenario.I_inj_nA != 0.0:
        iclamp = h.IClamp(sec(scenario.inj_x_norm))
        iclamp.delay = 0.0
        iclamp.dur = scenario.t_stop_ms
        iclamp.amp = scenario.I_inj_nA

    t_vec = h.Vector().record(h._ref_t)
    v_vecs = [
        h.Vector().record(sec(float(xn))._ref_v) for xn in scenario.sample_x_norm
    ]

    imem_rec = None
    imem_handles = None
    if record_imem:
        from fem_neuron._validation.line_source import record_neuron_segment_imem
        imem_rec, imem_handles = record_neuron_segment_imem([sec])

    h.dt = scenario.dt_ms
    h.finitialize(scenario.v_init_mV)         # absolute init, not E_pas
    h.continuerun(scenario.t_stop_ms)

    t_ms = np.asarray(t_vec.to_python())
    v_mV = np.array([np.asarray(v.to_python()) for v in v_vecs])
    extra = {"iclamp_amp_nA": scenario.I_inj_nA, "iclamp_x_norm": scenario.inj_x_norm}
    if record_imem:
        from fem_neuron._validation.line_source import finalize_neuron_recording
        extra["imem_recording"] = finalize_neuron_recording(imem_rec, imem_handles, t_vec)

    return SimResult(
        label="NEURON",
        t_s=t_ms * 1e-3,
        x_um=np.asarray(scenario.sample_x_norm) * scenario.L_um,
        V_m_xt_V=v_mV * 1e-3,
        extra=extra,
    )


# =============================================================================
# Analytic reference (uniform RC decay — relevant only when there's no spatial gradient)
# =============================================================================


def analytic_uniform_rc_decay(scenario: CylinderScenario, t_s: np.ndarray) -> np.ndarray:
    """V_m(t) for a spatially uniform cable: V(t) = E_leak + (V_0 - E_leak) e^{-t/τ}."""
    return scenario.e_leak_V + (scenario.v_init_V - scenario.e_leak_V) * np.exp(
        -t_s / scenario.tau_m_s
    )


def analytic_iclamp_steady_state_mV(scenario: CylinderScenario) -> np.ndarray:
    """V_m(x) [mV] at steady state for IClamp at one end of a sealed cylinder.

    Reuses `cable_analytic.sealed_cylinder_steady_state_voltage_mV` (which
    works in NEURON units), then offsets by E_leak so the result is
    *absolute* V_m and converts back to mV. The injection is assumed at x=0
    (which corresponds to `inj_x_norm=0.0`); for `inj_x_norm` != 0 we just
    return the relaxation value (no closed form available without re-derivation).
    """
    from fem_neuron._validation.cable_analytic import sealed_cylinder_steady_state_voltage_mV

    if scenario.inj_x_norm != 0.0:
        # Punt — only valid for IClamp at x=0.
        return None
    if scenario.I_inj_nA == 0.0:
        return None

    v_at = np.array([
        sealed_cylinder_steady_state_voltage_mV(
            x_um=x,
            I0_nA=scenario.I_inj_nA,
            d_um=scenario.diam_um,
            L_um=scenario.L_um,
            Ra_ohm_cm=scenario.Ra_ohm_cm,
            Rm_ohm_cm2=scenario.Rm_ohm_cm2,
        )
        for x in scenario.L_um * np.asarray(scenario.sample_x_norm)
    ])
    return v_at + scenario.e_leak_mV  # convert relative-to-rest → absolute
