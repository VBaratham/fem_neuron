"""Shared FEM-validation utilities: ECS-probe DOF lookup, per-step
recorder, and Picard-capable solver loop.

Originally co-located with `cylinder_compare.py`, where the M2-M3
single-cylinder validation harness lived. Promoted to a top-level
module after `cell_compare.py` started reaching back into
cylinder_compare for these classes — both files now import from here.

Three building blocks:

  * ``_locate_ecs_dofs_at_probes`` — given 3D probe coords (µm), find
    the closest membrane-DOF/ECS-DOF for V_e recording.
  * ``_PhiMRecorder`` — accumulates V_m, phi_i, phi_e, ICS/ECS
    concentrations, codegen mech state at sample DOFs each timestep.
    Optional periodic flush to ``trace_fem_partial.npz`` for
    inspecting long Picard runs mid-simulation.
  * ``_RecordingSolverKNPEMI`` — wraps cgx's `SolverKNPEMI` to expose
    the per-step body of its solve loop, sandwiched between
    pre-/post-step hooks. Implements optional Picard fixed-point
    coupling between PDE solve and gate update (config option
    ``solver.picard_max_iters``). With Picard off, it's identical to
    cgx's legacy operator-splitting scheme.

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
            cn_half = bool(_fem_cfg.solver.cn_half_step)

            if cn_half:
                # Crank-Nicolson half-step: V_n -> V_{n+1/2} (gates_n,
                # dt/2) -> gate update at midpoint (full dt) ->
                # V_{n+1/2} -> V_{n+1} (gates_{n+1}, dt/2). Eliminates
                # operator-split lag and gives O(dt^2) accuracy. Costs
                # 2 LHS reassemblies + 2 KSP solves per FEM step.
                #
                # The variational form is linear in p.dt (a Constant);
                # changing p.dt.value before assemble() is enough to
                # produce a half-step LHS+RHS without rebuilding forms.
                # phi_m_prev plays its existing dual role (previous-V
                # for d/dt + explicit-current voltage); after half-step
                # 1 it equals V_{n+1/2}, which is the correct
                # "previous V" for half-step 2 — no manual restore.
                full_dt = float(dt.value)
                half_dt = full_dt / 2.0
                n_iters_total = 0

                # ---- Half-step 1: V_n -> V_{n+1/2}, gates fixed ----
                dt.value = half_dt
                s.assemble()
                if i == 1 and not p.dirichlet_bcs and not p.pin_ecs_potential:
                    s.create_and_set_nullspace()
                t_solve_0 = time.time()
                s.ksp.solve(s.b, s.x)
                s.x.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
                n_iters_total += s.ksp.getIterationNumber()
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
                # phi_m_prev == V_{n+1/2}; concentrations advanced dt/2

                # ---- Gate update at midpoint, full dt ----
                # HH/codegen update_gating_variables advances gates by
                # dt_ode * time_steps_ODE = full dt regardless of
                # p.dt.value, since dt_ode is set at problem-init time
                # from the original config dt and not re-derived.
                if p.gating_variables:
                    for model in p.ionic_models:
                        if hasattr(model, "update_t_mod"):
                            model.update_t_mod()
                        if hasattr(model, "update_gating_variables"):
                            model.update_gating_variables()

                # ---- Half-step 2: V_{n+1/2} -> V_{n+1} with new gates ----
                s.assemble()
                s.ksp.solve(s.b, s.x)
                s.x.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
                n_iters_total += s.ksp.getIterationNumber()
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
                # phi_m_prev == V_{n+1}; concentrations advanced full dt
                t_post_0 = time.time()

                # Restore dt for any downstream code expecting full dt.
                dt.value = full_dt
                n_iters = n_iters_total

            else:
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

