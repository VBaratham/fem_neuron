"""Shared FEM-validation utilities: ECS-probe DOF lookup, per-step
recorder, and the solve loop driver used by the comparison harnesses.

Building blocks:

  * ``_locate_ecs_dofs_at_probes`` — given 3D probe coords (µm), find
    the closest membrane-DOF/ECS-DOF for V_e recording.
  * ``_ecs_probe_interpolation`` — phi_e at the probe itself, interpolated
    in the ECS cell that contains it.
  * ``_PhiMRecorder`` — accumulates V_m, phi_i, phi_e, ICS/ECS
    concentrations, codegen mech state at sample DOFs each timestep.
  * ``_RecordingSolverKNPEMI`` — wraps cgx's ``SolverKNPEMI`` to expose
    the per-step body of its solve loop, sandwiched between pre/post-
    step hooks. Implicit-Euler step with cgx's linearized-implicit
    channel-conductance LHS (see ``solver.cn_implicit_g``).

Names start with an underscore for historical reasons; they're shared
private API between the validation modules, not stable end-user
exports.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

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


def _ecs_probe_interpolation(problem, probe_xyz_um: np.ndarray):
    """Linear interpolation of phi_e at each probe, from the ECS cell it is in.

    Returns (dofs, weights, xyz_um): V_e = sum(phi_e[dofs] * weights, axis=1),
    summed over MPI ranks. A probe outside the ECS (inside the cell body)
    falls back to the nearest ECS DOF; ``xyz_um`` holds where each value is
    really read.
    """
    import dolfinx
    from mpi4py import MPI
    fs = problem.wh[1][problem.N_ions].function_space
    mesh, tdim = problem.mesh, problem.mesh.topology.dim
    xyz_um = np.array(probe_xyz_um, dtype=np.float64).reshape(-1, 3)
    n, comm = len(xyz_um), mesh.comm
    cells = np.sort(problem.subdomains.indices[problem.subdomains.values == 2])
    coords = fs.tabulate_dof_coordinates()
    if fs.dofmap.cell_dofs(0).size != tdim + 1:
        raise NotImplementedError("probe interpolation needs linear elements")
    dofs = np.zeros((n, tdim + 1), dtype=np.int64)
    weights = np.zeros((n, tdim + 1))
    inside = np.zeros(n, dtype=bool)
    tree = dolfinx.geometry.bb_tree(mesh, tdim, entities=cells.astype(np.int32),
                                    padding=1e-12)
    hits = dolfinx.geometry.compute_collisions_points(tree, xyz_um * 1e-6)
    for i in range(n):
        best = -1e-6   # tolerance: barycentric coordinates are 0..1
        for c in hits.links(i):
            d = fs.dofmap.cell_dofs(int(c))
            x = coords[d]
            lam = np.linalg.solve((x[1:] - x[0]).T, xyz_um[i] * 1e-6 - x[0])
            lam = np.r_[1.0 - lam.sum(), lam]
            if lam.min() > best:
                best, dofs[i], weights[i], inside[i] = lam.min(), d, lam, True
    # One rank per probe; the others contribute nothing.
    winner = np.empty(n, dtype=np.int64)
    comm.Allreduce(np.where(inside, comm.rank, comm.size).astype(np.int64), winner, op=MPI.MIN)
    weights[winner != comm.rank] = 0.0
    outside = np.flatnonzero(winner == comm.size)
    if len(outside):
        cand = np.unique(np.concatenate([fs.dofmap.cell_dofs(int(c)) for c in cells]))
        cand = cand[cand < fs.dofmap.index_map.size_local]
        for i in outside:
            r = np.linalg.norm(coords[cand] - xyz_um[i] * 1e-6, axis=1)
            k = int(np.argmin(r)) if len(r) else 0
            dist, rank = comm.allreduce((float(r[k]) if len(r) else np.inf, comm.rank), op=MPI.MINLOC)
            snapped = None
            if rank == comm.rank:
                dofs[i], weights[i] = cand[k], [1.0] + [0.0] * tdim
                snapped = coords[cand[k]] * 1e6
            asked, xyz_um[i] = xyz_um[i].copy(), comm.bcast(snapped, root=rank)
            if comm.rank == 0:
                print(f"[fem_neuron] V_e probe {asked.round(1).tolist()} µm is not in the "
                      f"extracellular space; reading {dist * 1e6:.1f} µm away", flush=True)
    return dofs, weights, xyz_um


class _PhiMRecorder:
    """Stores phi_m_prev, phi_i, phi_e, plus per-ion ICS/ECS concentrations
    at sample_dofs each timestep.

    The concentration recording lets us quantify dQ/dt = F * Σ z_k d<c_k>/dt
    integrated over ICS — the rate at which the bulk is "absorbing" charge
    into concentration changes, vs flowing out through the membrane.
    """

    def __init__(self, problem, sample_dofs: np.ndarray, n_steps: int,
                 probe_dofs: np.ndarray | None = None,
                 probe_weights: np.ndarray | None = None,
                 slice_extractor=None,
                 owns_mask: np.ndarray | None = None):
        self.problem = problem
        self.sample_dofs = sample_dofs
        self.probe_dofs = probe_dofs if probe_dofs is not None else np.zeros(0, dtype=np.int32)
        # None: probe_dofs holds one DOF per probe, else (probes, 4) with weights.
        self.probe_weights = probe_weights
        self.slice_extractor = slice_extractor
        self.slice_snapshots: list = [] if slice_extractor is not None else []
        self.n_steps = n_steps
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
            v = p.wh[1][p.N_ions].x.array[self.probe_dofs]
            if self.probe_weights is not None:
                v = p.mesh.comm.allreduce(np.sum(v * self.probe_weights, axis=1))
            self.V_e_probe_xt_V[:, si] = v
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
                if name.endswith("_lhs"):
                    continue
                if any(name.startswith(pfx) for pfx in self._MECH_STATE_PREFIXES):
                    val = getattr(p, name, None)
                    if hasattr(val, "x") and hasattr(val.x, "array"):
                        self._mech_state_keys.append(name)
        # Ion currents only exist once a mechanism's first update has run.
        for name in self._MECH_CURRENT_NAMES:
            if name not in self._mech_state_keys and hasattr(p, name):
                self._mech_state_keys.append(name)
        for k in self._mech_state_keys:
            if k not in self._mech_state_xt:
                self._mech_state_xt[k] = np.zeros(
                    (len(safe), self.n_steps + 1), dtype=np.float64,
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

        # With the linearized-implicit conductance on the LHS, the matrix
        # holds g(gates). Models with `sync_lhs_state` read g from a gate
        # snapshot refreshed only at reassembly, so a stale matrix stays
        # consistent with its RHS counterpart. For any other gated model a
        # stale matrix injects a spurious (g_old - g_new) * V_n current.
        lhs_has_gates = bool(getattr(p, "use_implicit_g_LHS", False)) and any(
            hasattr(m, "_eval_g_for_ion") and hasattr(m, "update_gating_variables")
            and not hasattr(m, "sync_lhs_state")
            for m in p.ionic_models
        )
        prob = self.recorder.problem
        if lhs_has_gates and (
            bool(getattr(prob, "_reuse_lhs_matrix", False))
            or int(getattr(prob, "_reassemble_lhs_every", 1)) > 1
        ):
            import warnings
            warnings.warn(
                "reuse_lhs_matrix / reassemble_lhs_every > 1 ignored: with "
                "solver.cn_implicit_g the LHS depends on gating variables and "
                "must be reassembled every step.",
                stacklevel=2,
            )
            prob._reuse_lhs_matrix = False
            prob._reassemble_lhs_every = 1

        from fem_neuron.config import config as _fem_config
        dv_trigger_V = float(_fem_config.solver.reassemble_lhs_dv_mV) * 1e-3
        strided = (
            bool(getattr(prob, "_reuse_lhs_matrix", False))
            or int(getattr(prob, "_reassemble_lhs_every", 1)) > 1
        )
        gated_snapshot = bool(getattr(p, "use_implicit_g_LHS", False)) and any(
            hasattr(m, "sync_lhs_state") and hasattr(m, "update_gating_variables")
            for m in p.ionic_models
        )
        if strided and gated_snapshot and dv_trigger_V <= 0:
            # A fixed stride alone diverged at AP onset (M&S j7, stride 5;
            # M&S iseg cylinder, stride 10).
            dv_trigger_V = 1e-3
            print("[FEM] LHS stride with gated channels: also reassembling when "
                  "V_m moves > 1 mV (solver.reassemble_lhs_dv_mV)", flush=True)
        membrane_dofs = None
        v_at_assembly = None
        if dv_trigger_V > 0:
            from CGx.utils.misc import flatten_list
            fdim = p.mesh.topology.dim - 1
            facets = p.boundaries.indices[
                np.isin(p.boundaries.values, flatten_list([p.gamma_tags]))
            ]
            membrane_dofs = dfx.fem.locate_dofs_topological(p.V, fdim, facets)
        n_lhs_assemblies = 0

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
            # `t` is already the end of this step. NEURON's IClamp tests the
            # step's midpoint, so a clamp starting at t=del first acts on
            # the step from del to del+dt.
            problem = self.recorder.problem
            t_mid = float(t.value) - 0.5 * float(problem.dt.value)
            apply_iclamp_schedules(problem, t_mid)
            apply_bulk_source_schedules(problem, t_mid)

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

            # One implicit-Euler step: gates update from V_n, then
            # PDE solves for V_{n+1}. Stable for HH-style dynamics
            # because cgx's variational form picks up the linearized-
            # implicit g term on the LHS at membrane DOFs (see
            # ``solver.cn_implicit_g`` and KNPEMIx_problem's
            # ``use_implicit_g_LHS``); without that the explicit-V_n
            # treatment of channel currents diverges at AP threshold.
            if p.gating_variables:
                for model in p.ionic_models:
                    # Duck-typed so codegen-emitted IonicModel
                    # subclasses get their gating updates too.
                    if hasattr(model, "update_t_mod"):
                        model.update_t_mod()
                    if hasattr(model, "update_gating_variables"):
                        model.update_gating_variables()

            # LHS-stride policy: cgx's bilinear form has time-varying
            # coefficients (Nernst-Planck flux uses c_prev), but
            # concentrations evolve slowly relative to dt for typical
            # HH-only scenarios — N>1 amortizes the assembly cost. RHS
            # depends on phi_m_prev + gates and is rebuilt every step.
            if reuse_forever and i > 1:
                lhs_now = False
            elif reasm_every > 1:
                lhs_now = (i == 1) or (i % reasm_every == 1)
            else:
                lhs_now = True
            if not lhs_now and membrane_dofs is not None:
                v_now = p.phi_m_prev.x.array[membrane_dofs]
                lhs_now = float(np.max(np.abs(v_now - v_at_assembly))) > dv_trigger_V
            if lhs_now:
                n_lhs_assemblies += 1
                if membrane_dofs is not None:
                    v_at_assembly = p.phi_m_prev.x.array[membrane_dofs].copy()
                for model in p.ionic_models:
                    if hasattr(model, "sync_lhs_state"):
                        model.sync_lhs_state()
                s.assemble()
            else:
                with s.b.localForm() as loc: loc.set(0.0)
                import multiphenicsx.fem.petsc as _mpx
                _mpx.assemble_vector_block(
                    s.b, prob.L, prob.a,
                    bcs=prob.bcs, restriction=prob.restriction,
                )

            if i == 1 and not p.dirichlet_bcs and not p.pin_ecs_potential:
                s.create_and_set_nullspace()
            t_solve_0 = time.time()
            s.ksp.solve(s.b, s.x)
            s.x.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
            n_iters = s.ksp.getIterationNumber()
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
            t_record_0 = time.time()

            self.recorder(step_i=i, t_s=float(t.value))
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
                    f"  ksp avg iters: {pt['ksp_iters_total']/n:.1f}\n"
                    f"  LHS assemblies: {n_lhs_assemblies}/{n}",
                    flush=True,
                )

