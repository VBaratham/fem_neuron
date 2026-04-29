"""Validation harness for branched cells (M4 stage 3a).

Mirrors `cylinder_compare.run_fem` but for a `BranchedScenario` that
specifies arbitrary 3D-positioned cylinder sections. We build a graded
gmsh mesh via `mesh.branched.cylinder_branched_to_xdmf`, then run cgx
KNP-EMI on it.

Position bookkeeping:
  - V_m sample positions are given as 3D points in µm (matching the
    section pt3d frame). Each lookup finds the nearest membrane DOF.
  - IClamp injection point is given as a 3D position; the injection
    region is the set of ICS cells whose centroid lies within
    `inj_radius_um` of that point.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class BranchedScenario:
    """Scenario for a branched cell built from explicit pt3d polylines.

    All sections must share `diameter_um` (M4 stage 3a). Variable
    diameter is on the M4 stage 3b roadmap.
    """
    sections: list                   # list[SectionPath] from mesh.branched
    Ra_ohm_cm: float = 100.0
    Rm_ohm_cm2: float = 10_000.0
    Cm_uF_cm2: float = 1.0
    e_leak_mV: float = -70.0
    v_init_mV: float = -70.0
    t_stop_ms: float = 30.0
    dt_ms: float = 0.5
    mechanism: str = "passive"

    # IClamp: location in 3D µm (one of the section pt3d points typically)
    # and the radius of the injection region in µm. Cells whose centroid
    # lies within `inj_radius_um` of `inj_position_um` get the source.
    I_inj_nA: float = 0.0
    inj_position_um: tuple[float, float, float] | None = None
    inj_radius_um: float = 5.0

    # V_m sampling: 3D positions to record V_m at (each must be on or
    # near a membrane facet — we snap to the nearest membrane DOF).
    sample_positions_um: tuple[tuple[float, float, float], ...] = ()

    # V_e probes in the bulk ECS (3D positions in µm). Snapped to the
    # nearest ECS-only DOF (excluding membrane DOFs, whose phi_e is the
    # membrane-side trace and is not bulk ECS).
    probe_positions_um: tuple[tuple[float, float, float], ...] = ()

    # Mesh sizing (graded gmsh). When any of these is None, the runner
    # falls back to ``fem_neuron.config.mesh.*`` — this is the path used
    # when the shim builds a scenario, so process-global mutations of
    # ``config.mesh.h_membrane_um`` etc. take effect without scripts
    # threading them through. Existing scripts that pass numeric values
    # are unaffected.
    ecs_pad_um: float | None = None
    graded_h_membrane_um: float | None = None
    graded_h_outer_um: float | None = None
    graded_grade_distance_um: float | None = None
    optimize_netgen: bool = False

    # Perf: if True, assemble the LHS block matrix at step 1 only and
    # reuse it for every subsequent step (== reassemble_lhs_every=∞).
    # Equivalent to setting reassemble_lhs_every very large. Kept for
    # backwards compat / clarity in passive driver scripts.
    reuse_lhs_matrix: bool = False
    # Perf: reassemble the LHS block matrix every N steps (1 = current
    # cgx default, every step). Higher values amortize assembly cost
    # across many steps — works as long as the form's time-varying
    # coefficients (c_prev for Nernst-Planck, σ_k via Nernst-Einstein)
    # change slowly relative to N·dt. HH gating affects only the RHS,
    # not the LHS, so this is safe for HH if concentrations are stable.
    # Set to 0 to use cgx's default (every step).
    reassemble_lhs_every: int = 1
    # KSP relative tolerance. cgx default 1e-8 is the floor for
    # KNP-EMI; do not relax. Field exposed for non-KNP-EMI use.
    ksp_rtol: float | None = None
    # KSP warm-start (non-zero initial guess). cgx default = True.
    # Set False to opt out — useful for measuring how much warm-start
    # saves, not as a perf default.
    ksp_nonzero_initial_guess: bool | None = None

    # Outer-wall BC mode. "dirichlet" = full Dirichlet on phi_e and (by
    # default) ion concentrations at the wall — concentrations pin is the
    # cgx default that we found buggy in M1, so we default to the
    # patched-off path here. "pin_ecs" = pure Neumann at the wall plus a
    # single-point gauge on phi_e.
    outer_wall_bc: str = "dirichlet"
    dirichlet_concentrations_at_wall: bool = False

    direct_solver: bool = False

    # Per-section mechanism specs. When non-empty, each entry is the
    # list of (IonicModel-class, kwargs) tuples to instantiate for the
    # i-th section in `sections`. The mesher emits per-section
    # `gamma_tags` (one per `SectionPath`); each IonicModel is scoped
    # to its section's tag via `tags=(<that_tag>,)`. When empty (the
    # default), the legacy single-mechanism path is taken — every
    # mech applies to every section's membrane uniformly.
    per_section_mechanisms: tuple[tuple[tuple[type, dict], ...], ...] = ()

    # Per-section membrane capacitance (µF/cm²). When set, each section's
    # cm is plumbed through to cgx as a per-membrane-tag override so the
    # FEM solve uses the correct cm per-section. Required for M&S
    # myelinated-axon biophysics (cm = 0.04 µF/cm² for myelin sections,
    # 1.0 elsewhere). Default empty → uniform `Cm_uF_cm2` everywhere.
    per_section_cm_uF_cm2: tuple[float, ...] = ()

    # Index of the IClamp's section in `sections` (when known from the
    # shim). Used by the Neumann IClamp method to pick the right
    # gamma_tag. -1 = unknown; the runner falls back to closest-centroid
    # matching (works on small Y-junction tests but breaks on real cells
    # where many sections cluster in 3D).
    iclamp_section_idx: int = -1

    # IClamp temporal envelope (ms). Default delay=0, dur=infinity =>
    # IClamp on for the full simulation. NEURON's IClamp.delay/.dur
    # are honored when the shim plumbs them through.
    iclamp_delay_ms: float = 0.0
    iclamp_dur_ms: float = float("inf")

    # Multiple IClamps. When non-empty, iterated instead of the legacy
    # scalar IClamp fields (I_inj_nA, inj_position_um, ...). Each entry
    # is a dict with keys:
    #   I_inj_nA (float)
    #   section_idx (int)        # for neumann path
    #   inj_position_um (tuple)  # for bulk_source path
    #   inj_radius_um (float)
    #   delay_ms (float)
    #   dur_ms (float)
    # When empty, falls back to the single-IClamp scalar fields above.
    iclamps: tuple = ()

    @property
    def g_leak_S_per_m2(self) -> float:
        return 1.0 / self.Rm_ohm_cm2 * 1e4

    @property
    def C_M_F_per_m2(self) -> float:
        return self.Cm_uF_cm2 * 1e-2

    @property
    def e_leak_V(self) -> float:
        return self.e_leak_mV * 1e-3

    @property
    def v_init_V(self) -> float:
        return self.v_init_mV * 1e-3


@dataclass
class BranchedSimResult:
    label: str
    t_s: np.ndarray                  # (n_t,)
    sample_positions_um: np.ndarray  # (n_samples, 3) — actual snapped positions
    V_m_xt_V: np.ndarray             # (n_samples, n_t) in volts
    extra: dict = field(default_factory=dict)


def _locate_membrane_dofs_at_3d_points(
    function_space, problem, target_xyz_um: np.ndarray
):
    """Find one membrane DOF per target 3D position. MPI-aware.

    Returns (dof_indices, snapped_positions_um, owns_mask). Each rank
    picks the closest LOCALLY-OWNED membrane DOF; MPI Allreduce(MIN)
    on distance picks the global winner per target. `chosen_dofs[i]`
    is meaningful only on the owning rank (`owns_mask[i] == True`);
    other ranks have -1.
    """
    import dolfinx
    from mpi4py import MPI
    fdim = problem.mesh.topology.dim - 1
    membrane_facets = problem.boundaries.indices[problem.boundaries.values == 4]
    membrane_dofs = dolfinx.fem.locate_dofs_topological(
        function_space, fdim, membrane_facets
    )
    n_local = function_space.dofmap.index_map.size_local
    bs = function_space.dofmap.index_map_bs
    owned_full_mask = membrane_dofs < (n_local * bs)
    owned_mem_dofs = membrane_dofs[owned_full_mask]
    dof_coords_m = function_space.tabulate_dof_coordinates()
    owned_coords_m = dof_coords_m[owned_mem_dofs]

    targets_m = target_xyz_um * 1e-6
    n = target_xyz_um.shape[0]
    comm = problem.mesh.comm
    rank = comm.rank

    local_d2 = np.full(n, np.inf, dtype=np.float64)
    local_dof = np.full(n, -1, dtype=np.int64)
    local_xyz = np.zeros((n, 3), dtype=np.float64)
    if owned_coords_m.shape[0] > 0:
        for i in range(n):
            d2 = np.sum((owned_coords_m - targets_m[i]) ** 2, axis=1)
            best = int(np.argmin(d2))
            local_d2[i] = float(d2[best])
            local_dof[i] = int(owned_mem_dofs[best])
            local_xyz[i] = owned_coords_m[best]

    global_min_d2 = np.empty(n, dtype=np.float64)
    comm.Allreduce(local_d2, global_min_d2, op=MPI.MIN)
    int_max = np.iinfo(np.int32).max
    candidate_rank = np.where(
        local_d2 <= global_min_d2 + 1e-30,
        np.int32(rank),
        np.int32(int_max),
    )
    winning_rank = np.empty(n, dtype=np.int32)
    comm.Allreduce(candidate_rank, winning_rank, op=MPI.MIN)
    owns_mask = (winning_rank == rank)

    chosen_dofs = np.where(owns_mask, local_dof, -1).astype(np.int64)
    # Snapped position: each rank reports its local choice; sum (with
    # zeros from non-owners) gives the owning-rank's coords on every rank.
    snapped_local = np.where(
        owns_mask[:, None], local_xyz * 1e6, np.zeros_like(local_xyz),
    )
    snapped_um = np.empty_like(snapped_local)
    comm.Allreduce(snapped_local, snapped_um, op=MPI.SUM)
    return chosen_dofs, snapped_um, owns_mask


def run_fem_branched(scenario: BranchedScenario, work_dir: Path,
                     slice_spec: dict | None = None) -> BranchedSimResult:
    """Run a branched-cell KNP-EMI FEM simulation. Returns V_m at the
    requested 3D sample positions over time.
    """
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    import yaml
    import dolfinx

    from fem_neuron.mesh.branched import BranchedMeshSpec, cylinder_branched_to_xdmf
    from fem_neuron.mechanisms import (
        PassiveLeak,
        apply_intracellular_current_injection,
    )
    from CGx.KNPEMI.KNPEMIx_problem import ProblemKNPEMI
    from fem_neuron.config import config as _fem_config

    from fem_neuron._validation.cylinder_compare import (
        _PhiMRecorder, _RecordingSolverKNPEMI, _locate_ecs_dofs_at_probes,
    )

    # Build the mesh — fields with None defaults pull from the config
    # singleton so process-global lever changes propagate without
    # scenario fields needing to be re-set.
    ecs_pad_um = (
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
    use_per_section_tags = bool(scenario.per_section_mechanisms)
    mesh_spec = BranchedMeshSpec(
        sections=scenario.sections,
        ecs_pad_um=ecs_pad_um,
        h_membrane_um=h_membrane_um,
        h_outer_um=h_outer_um,
        grade_distance_um=grade_distance_um,
        optimize_netgen=scenario.optimize_netgen,
        per_section_tags=use_per_section_tags,
    )
    mesh_stem = work_dir / "branched"
    mesh_path = cylinder_branched_to_xdmf(mesh_spec, mesh_stem)
    membrane_tags = mesh_spec.membrane_tags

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
        "tags": {"intra": [1], "extra": 2, "membrane": list(membrane_tags), "boundary": [3]},
        "ics_tags": [1],
        "ecs_tags": [2],
        "boundary_tags": [3],
        "membrane_tags": list(membrane_tags),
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
            # scenario.direct_solver=False is the legacy default; fall
            # back to config.solver.direct_solver so the config flag
            # actually engages MUMPS (otherwise cgx silently uses
            # iterative regardless).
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
    # Per-step LHS reuse — when scenario fields are at the legacy
    # defaults (False / 1), fall back to config.solver.* so users
    # can opt in via the global lever.
    reuse_lhs = (
        scenario.reuse_lhs_matrix
        if scenario.reuse_lhs_matrix
        else _fem_config.solver.reuse_lhs_matrix
    )
    reasm_every = max(1, int(
        scenario.reassemble_lhs_every
        if scenario.reassemble_lhs_every != 1
        else _fem_config.solver.reassemble_lhs_every
    ))
    problem._reuse_lhs_matrix = bool(reuse_lhs)
    problem._reassemble_lhs_every = reasm_every
    if scenario.mechanism == "passive":
        problem.g_Na_leak.value = 0.0
        problem.g_K_leak.value = 0.0
        problem.g_Cl_leak.value = 0.0
    elif scenario.mechanism == "hh":
        pass
    elif scenario.mechanism == "hh_generated":
        # M6-codegen translation of NEURON's hh.mod handles its own leak
        # via the il = gl*(v - el) NMODL block; zero out cgx's per-ion
        # leak conductances so we don't double-count.
        problem.g_Na_leak.value = 0.0
        problem.g_K_leak.value = 0.0
        problem.g_Cl_leak.value = 0.0
    elif scenario.mechanism == "custom":
        # Heterogeneous / per-section dispatch path. Codegen-emitted
        # IonicModels handle membrane currents themselves (NMODL leak
        # blocks etc.), so cgx's built-in per-ion leak conductances
        # must be zeroed — otherwise we double-count leak. Same as
        # the passive case for the same reason.
        problem.g_Na_leak.value = 0.0
        problem.g_K_leak.value = 0.0
        problem.g_Cl_leak.value = 0.0
    else:
        raise ValueError(f"Unknown mechanism: {scenario.mechanism!r}")
    problem.set_initial_conditions()

    # IClamp setup. Iterates over a list of per-IClamp specs:
    # - if scenario.iclamps is non-empty (multi-IClamp from shim), use that
    # - else if scenario.I_inj_nA is non-zero, treat the scalar fields as
    #   one IClamp (legacy single-IClamp path)
    # - else no IClamp
    if scenario.iclamps:
        iclamp_specs = list(scenario.iclamps)
    elif scenario.I_inj_nA != 0.0 and scenario.inj_position_um is not None:
        iclamp_specs = [{
            "I_inj_nA": scenario.I_inj_nA,
            "section_idx": scenario.iclamp_section_idx,
            "inj_position_um": scenario.inj_position_um,
            "inj_radius_um": scenario.inj_radius_um,
            "delay_ms": scenario.iclamp_delay_ms,
            "dur_ms": scenario.iclamp_dur_ms,
        }]
    else:
        iclamp_specs = []

    if iclamp_specs:
        method = _fem_config.solver.iclamp_method
        from fem_neuron.mesh.branched import TAG_MEMBRANE, TAG_MEMBRANE_BASE
        for k, spec in enumerate(iclamp_specs):
            if method == "neumann":
                from fem_neuron.mechanisms.iclamp_neumann import (
                    apply_iclamp_at_membrane,
                )
                # Pick the gamma_tag. For per-section dispatch, prefer
                # the explicit section_idx; fall back to closest-centroid
                # against inj_position_um. For legacy single-mech path,
                # just use TAG_MEMBRANE.
                if scenario.per_section_mechanisms:
                    section_idx = int(spec.get("section_idx", -1))
                    if section_idx >= 0:
                        gamma_tag = TAG_MEMBRANE_BASE + section_idx
                    else:
                        inj_xyz = np.asarray(
                            spec["inj_position_um"], dtype=np.float64
                        )
                        best_idx = 0
                        best_d2 = np.inf
                        for i, sec_path in enumerate(scenario.sections):
                            pts = sec_path.points_um
                            d2 = float(np.sum(
                                (pts.mean(axis=0) - inj_xyz) ** 2
                            ))
                            if d2 < best_d2:
                                best_d2 = d2
                                best_idx = i
                        gamma_tag = TAG_MEMBRANE_BASE + best_idx
                else:
                    gamma_tag = TAG_MEMBRANE
                diag = apply_iclamp_at_membrane(
                    problem,
                    gamma_tag=gamma_tag,
                    I_inj_nA=float(spec["I_inj_nA"]),
                    delay_ms=float(spec.get("delay_ms", 0.0)),
                    dur_ms=float(spec.get("dur_ms", float("inf"))),
                )
                if problem.mesh.comm.rank == 0:
                    print(
                        f"[branched IClamp #{k}] neumann gamma_tag="
                        f"{diag['gamma_tag']}, area={diag['area_m2']*1e12:.1f} µm², "
                        f"I_density={diag['I_density_A_per_m2']:.3e} A/m², "
                        f"delay={diag['delay_ms']:.2f} ms, dur={diag['dur_ms']} ms",
                        flush=True,
                    )
            elif method == "bulk_source":
                inj_xyz_m = (
                    np.asarray(spec["inj_position_um"], dtype=np.float64) * 1e-6
                )
                inj_r_m2 = (float(spec["inj_radius_um"]) * 1e-6) ** 2

                def predicate(coords, _xyz=inj_xyz_m, _r2=inj_r_m2):
                    d2 = (
                        (coords[0] - _xyz[0]) ** 2
                        + (coords[1] - _xyz[1]) ** 2
                        + (coords[2] - _xyz[2]) ** 2
                    )
                    return d2 <= _r2

                diag = apply_intracellular_current_injection(
                    problem, region_predicate=predicate,
                    I_inj_nA=float(spec["I_inj_nA"]),
                    delay_ms=float(spec.get("delay_ms", 0.0)),
                    dur_ms=float(spec.get("dur_ms", float("inf"))),
                )
                if problem.mesh.comm.rank == 0:
                    print(
                        f"[branched IClamp #{k}] bulk-source: {diag['n_cells']} ICS cells, "
                        f"V={diag['volume_m3']*1e18:.1f} µm³, "
                        f"f_phi_i={diag['f_phi_i_value']:.3e}",
                        flush=True,
                    )
            else:
                raise ValueError(f"Unknown iclamp_method: {method!r}")

    if scenario.per_section_mechanisms:
        # Per-section dispatch — one IonicModel instance per (section,
        # mech), scoped to the section's gamma_tag.
        from fem_neuron.mesh.branched import TAG_MEMBRANE_BASE
        models = []
        for sec_idx, mech_specs in enumerate(scenario.per_section_mechanisms):
            tag = TAG_MEMBRANE_BASE + sec_idx
            for cls, kwargs in mech_specs:
                kwargs = {**kwargs, "tags": (tag,)}
                models.append(cls(problem, **kwargs))
    elif scenario.mechanism == "passive":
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
    problem.init_ionic_models(models)
    if any(hasattr(m, "update_gating_variables") for m in models):
        problem.gating_variables = True

    # Per-section membrane capacitance, when supplied. Maps each
    # section's gamma_tag (TAG_MEMBRANE_BASE + i) to its cm in F/m².
    # cgx's variational form then uses the per-tag value in every C_M
    # term. With per-section tags off, this dict is empty and cgx
    # falls back to the global C_M Constant for all tags.
    if scenario.per_section_cm_uF_cm2 and scenario.per_section_mechanisms:
        from fem_neuron.mesh.branched import TAG_MEMBRANE_BASE
        cm_by_tag = {
            TAG_MEMBRANE_BASE + i: float(cm) * 1e-2  # µF/cm² → F/m²
            for i, cm in enumerate(scenario.per_section_cm_uF_cm2)
        }
        problem.set_C_M_per_tag(cm_by_tag)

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
    # Snap V_m sample positions to nearest membrane DOFs (MPI-aware).
    if scenario.sample_positions_um:
        sample_xyz = np.asarray(scenario.sample_positions_um, dtype=np.float64)
        sample_dofs, snapped_um, sample_owns_mask = _locate_membrane_dofs_at_3d_points(
            problem.phi_m_prev.function_space, problem, sample_xyz,
        )
    else:
        sample_dofs = np.zeros(0, dtype=np.int32)
        snapped_um = np.zeros((0, 3), dtype=np.float64)
        sample_owns_mask = np.zeros(0, dtype=bool)
    # Optional V_e probe DOFs in the bulk ECS (excluding membrane DOFs).
    probe_dofs: np.ndarray | None = None
    probe_xyz_actual_um: np.ndarray | None = None
    if scenario.probe_positions_um:
        probe_xyz_um = np.asarray(scenario.probe_positions_um, dtype=np.float64)
        probe_dofs, probe_xyz_actual_um = _locate_ecs_dofs_at_probes(
            problem, probe_xyz_um,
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
    recorder = _PhiMRecorder(
        problem, sample_dofs, n_steps,
        probe_dofs=probe_dofs, slice_extractor=slice_extractor,
        owns_mask=sample_owns_mask,
    )
    solver = _RecordingSolverKNPEMI(
        problem, solver_config=problem.solver_config, recorder=recorder,
    )
    solver.solve()

    extra = {
        "phi_i_xt_V": recorder.phi_i_xt_V.copy(),
        "phi_e_xt_V": recorder.phi_e_xt_V.copy(),
        # Reproducibility — capture the full config that produced this run.
        # Snapshot is JSON-serializable so callers can persist alongside
        # any artifact (XDMF, MP4, plot PNG) for traceability.
        "config_snapshot": _fem_config.snapshot(),
    }
    if slice_extractor is not None:
        extra["slice_snapshots"] = recorder.slice_snapshots
        extra["slice_extractor"] = slice_extractor
    if scenario.probe_positions_um:
        extra["V_e_probe_xt_V"] = recorder.V_e_probe_xt_V.copy()
        extra["probe_positions_um_requested"] = np.asarray(scenario.probe_positions_um)
        extra["probe_positions_um_actual"] = probe_xyz_actual_um
    return BranchedSimResult(
        label="FEM_branched",
        t_s=recorder.t_s.copy(),
        sample_positions_um=snapped_um,
        V_m_xt_V=recorder.v_m_xt_V.copy(),
        extra=extra,
    )
