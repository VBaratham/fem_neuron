"""Emit a Python `IonicModel` subclass from a `MechSpec`.

Top-level helper: ``emit_python(spec, source_path) -> str`` returns the
full source text of a Python module that defines a
``CGx.KNPEMI.KNPEMIx_ionic_model.IonicModel`` subclass implementing the
mechanism described by ``spec``.

The output mirrors the original NMODL closely:
- NEURON-units PARAMETER defaults exposed as kwargs
- Per-STATE `dolfinx.fem.Function`s allocated in `_init` and seeded
  from the translated INITIAL block
- `_eval(ion_idx)` returns per-ion current contribution as UFL,
  routing nonspecific currents (e.g. hh.mod's `il`) through a
  configurable carrier ion (default Cl)
- `update_gating_variables()` runs the post-Sympy DERIVATIVE block as
  a vectorized numpy substep (V_m converted V→mV, dt converted s→ms
  at entry so the body stays unit-faithful to the .mod source)
- PROCEDURE / FUNCTION blocks emitted as module-level helpers

Scope is HH-style mechs (DERIVATIVE-cnexp, BREAKPOINT-conductance,
optional simple PROCEDURE/FUNCTION). KINETIC, NET_RECEIVE, POINTER, and
synapse-only mechs are out of scope here — they get their own slices.
"""

from __future__ import annotations

import textwrap
from datetime import datetime, timezone
from pathlib import Path

from neuron import nmodl as _nmodl
from neuron.nmodl import ast as _ast

from .mech_spec import MechSpec, Function, Procedure
from .translator import translate_block


# -----------------------------------------------------------------------------
# Public API.
# -----------------------------------------------------------------------------


def emit_python(spec: MechSpec, source_path: str | Path) -> str:
    """Render the full Python source for an IonicModel subclass."""
    class_name = _class_name_for(spec.suffix)
    header = _emit_header(spec, source_path)
    helpers = _emit_helpers(spec)
    cls = _emit_class(spec, class_name)
    return f"{header}\n\n{helpers}\n\n{cls}\n"


def write_python(spec: MechSpec, source_path: str | Path, out_path: str | Path) -> Path:
    """Convenience: render and write to disk. Returns the written Path."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    src = emit_python(spec, source_path)
    # Fail here, not later as a silently unregistered mechanism.
    compile(src, str(out_path), "exec")
    out_path.write_text(src)
    return out_path


# -----------------------------------------------------------------------------
# Sub-section emitters.
# -----------------------------------------------------------------------------


def _emit_header(spec: MechSpec, source_path: str | Path) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    src = str(source_path)
    return textwrap.dedent(f'''\
        """GENERATED — do not edit manually.

        Source:    {src}
        Suffix:    {spec.suffix}
        STATE:     {", ".join(spec.states) or "(none)"}
        Ions:      {", ".join(i.name for i in spec.ions) or "(none)"}
        Generated: {ts}

        Re-generate with::

            python -m fem_neuron.compile_mods <dir-with-mod-files>
        """

        from __future__ import annotations

        import dolfinx as dfx
        import numpy as np
        import ufl

        from CGx.KNPEMI.KNPEMIx_ionic_model import IonicModel
        from fem_neuron._codegen.runtime import as_scalar, ion_init_value, ion_read, ion_write, owned_dofs''')


def _emit_helpers(spec: MechSpec) -> str:
    """Module-level helpers: each FUNCTION and each PROCEDURE.

    PROCEDUREs return a dict of "outputs" — variables they assign that
    aren't declared LOCAL inside the procedure body. This is the
    convention NMODL uses to communicate from PROCEDURE-with-side-
    effects to ASSIGNED variables; we make it explicit by returning the
    dict.
    """
    parts: list[str] = []

    for fn in spec.functions:
        parts.append(_emit_function(fn))

    for proc in spec.procedures:
        parts.append(_emit_procedure(proc, spec))

    return "\n\n".join(parts) if parts else "# (no FUNCTION / PROCEDURE helpers)"


def _emit_function(fn: Function) -> str:
    """An NMODL FUNCTION that assigns to its own name to return."""
    args = ", ".join(fn.args)
    body_lines = translate_block(fn.body_ast, return_target=fn.name)
    if not body_lines:
        body_lines = ["return None"]
    body = "\n".join(f"    {ln}" for ln in body_lines)
    return f'def {fn.name}({args}):\n    """Translated NMODL FUNCTION {fn.name}."""\n{body}'


def _emit_procedure(proc: Procedure, spec: MechSpec | None = None) -> str:
    """An NMODL PROCEDURE — emit as a module-level helper returning a dict.

    Detects LOCAL-declared variables vs. globally assigned variables
    inside the procedure body. The latter become entries of the
    returned dict, mirroring NMODL semantics where PROCEDURE writes
    propagate to ASSIGNED variables visible from the caller.

    When `spec` is given, also rewrites bare cross-procedure call sites
    to plumb extra free-variable args through (e.g. `rates(v)` inside
    `trates`'s body becomes `rates(v, Ra, Rb, …)` so the called
    procedure's signature matches up).
    """
    locals_set = _collect_local_names(proc.body_ast)
    assigned = _collect_assigned_names(proc.body_ast)

    body_lines = translate_block(proc.body_ast)
    if spec is not None:
        body_lines = _rewrite_cross_procedure_calls(body_lines, spec, self_name=proc.name)
    if not body_lines:
        body_lines = ["pass"]
    body = "\n".join(f"    {ln}" for ln in body_lines)

    # Outputs include both AST-level assigned names AND names synthesized
    # by the cross-procedure rewrite (so trates' return forwards rates'
    # outputs). Internal capture vars (prefixed with `__`) are excluded.
    rewrite_assigned = _assigned_from_lines(body_lines)
    outputs = sorted(
        name for name in (assigned | rewrite_assigned)
        if name not in locals_set and not name.startswith("__")
    )

    # Free variables — NMODL GLOBALs (e.g. celsius) referenced but not
    # declared LOCAL or assigned. They become extra explicit args; the
    # caller passes them from instance state.
    declared = locals_set | assigned | rewrite_assigned | set(proc.args)
    declared -= _read_before_assigned(body_lines, (assigned | rewrite_assigned) - locals_set - set(proc.args))
    free_vars = _free_variables(body_lines, declared=declared)
    full_args = proc.args + sorted(free_vars)
    args = ", ".join(full_args)

    output_dict = ", ".join(f'"{n}": {n}' for n in outputs)
    if output_dict:
        return_line = f"    return {{{output_dict}}}"
    else:
        return_line = "    return {}"

    return (
        f'def {proc.name}({args}):\n'
        f'    """Translated NMODL PROCEDURE {proc.name}. Returns assigned vars as a dict."""\n'
        f'{body}\n'
        f'{return_line}'
    )


def _emit_class(spec: MechSpec, class_name: str) -> str:
    """Render the IonicModel subclass body."""

    init_signature = _emit_init_signature(spec)
    init_body = _emit_init_body(spec)
    str_body = f'        return "{class_name} (generated from {spec.suffix}.mod)"'

    init_block, init_factors = _emit_method_init(spec)
    eval_block = _emit_method_eval(spec)
    eval_g_block = _emit_method_eval_g(spec)
    update_block, update_factors = _emit_method_update_gating(spec)
    unset = [f for f in _current_terms(spec)[1] if f not in init_factors | update_factors]
    if unset:
        raise NotImplementedError(
            f"{spec.suffix}.mod: conductance factor(s) {unset} are not "
            f"computed in INITIAL or DERIVATIVE, so codegen can't evaluate them."
        )

    cls_lines = [
        f"class {class_name}(IonicModel):",
        f'    """Generated IonicModel for NMODL SUFFIX `{spec.suffix}`."""',
        "",
        f"    def __init__({init_signature}):",
    ]
    cls_lines.extend(textwrap.indent(init_body, " " * 8).splitlines())
    cls_lines.append("")
    cls_lines.append("    def __str__(self):")
    cls_lines.append(str_body)
    cls_lines.append("")
    cls_lines.extend(init_block.splitlines())
    cls_lines.append("")
    cls_lines.extend(eval_block.splitlines())
    cls_lines.append("")
    cls_lines.extend(eval_g_block.splitlines())
    cls_lines.append("")
    cls_lines.extend(_emit_method_sync_lhs(spec).splitlines())
    if update_block:
        cls_lines.append("")
        cls_lines.extend(update_block.splitlines())

    return "\n".join(cls_lines)


# -----------------------------------------------------------------------------
# Class methods.
# -----------------------------------------------------------------------------


def _emit_init_signature(spec: MechSpec) -> str:
    """Build the generated `__init__` signature.

    Avoids duplicate kwargs when a NMODL `PARAMETER` is named `celsius`
    (some channels declare celsius as a PARAMETER themselves to expose
    it as a per-instance override).
    """
    from fem_neuron.config import config as _fc

    parts = ["self", "problem", "*", "tags=None"]
    declared_param_names = {p.name for p in spec.parameters}
    for p in spec.parameters:
        default = p.default if p.default is not None else 0.0
        parts.append(f"{p.name}={default}")
    for evar, ion in _reversal_kwargs(spec).items():
        default = _NEURON_DEFAULT_REVERSAL_MV.get(ion)
        parts.append(f"{evar}={default!r}" if default is not None else f"{evar}=float('nan')")
    if _has_native_reversal_choice(spec):
        parts.append(f'reversal_source="{_fc.codegen.reversal_source_default}"')
    if _has_routed_currents(spec):
        parts.append('nonspecific_carrier="Cl"')
    if "celsius" not in declared_param_names:
        parts.append("celsius=6.3")
    # Sentinel default — when caller doesn't pass an explicit value,
    # the constructor body resolves to fem_neuron.config.solver.time_steps_ode.
    parts.append("time_steps_ODE=None")
    return ", ".join(parts)


def _emit_init_body(spec: MechSpec) -> str:
    """Constructor body: stash parameters in NEURON units + SI versions."""
    lines = [
        "super().__init__(problem, tags)",
    ]
    for p in spec.parameters:
        lines.append(f"self.{p.name} = float({p.name})  # {p.units or '<unitless>'}")
        si = _si_factor_for_unit(p.units)
        # Always emit the _si alias — even when factor is 1.0 (units that
        # are already SI, e.g. pS/µm² = S/m²) — so _eval can reference
        # self._<param>_si unconditionally without checking factor.
        lines.append(
            f"self._{p.name}_si = self.{p.name} * {si}  # {p.units or '<unitless>'} -> SI"
        )
    declared_param_names = {p.name for p in spec.parameters}
    for evar in _reversal_kwargs(spec):
        lines.append(f"self.{evar} = float({evar})  # mV")
        lines.append(f"self._{evar}_si = self.{evar} * 0.001  # mV -> SI")
    if _has_native_reversal_choice(spec):
        # 'nmodl_assigned': fixed e<ion> (NEURON-script semantics);
        # 'nernst': cgx's concentration-derived ion['E'].
        lines.append('if reversal_source not in ("nmodl_assigned", "nernst"):')
        lines.append("    raise ValueError(f\"reversal_source must be 'nmodl_assigned' or 'nernst'; got {reversal_source!r}\")")
        lines.append("self.reversal_source = reversal_source")
    if _has_routed_currents(spec):
        lines.append("self.nonspecific_carrier = nonspecific_carrier")
    if "celsius" not in declared_param_names:
        lines.append("self.celsius = float(celsius)")
    # time_steps_ODE: if caller didn't set it, fall back to config.solver.
    lines.append("if time_steps_ODE is None:")
    lines.append("    from fem_neuron.config import config as _fc")
    lines.append("    time_steps_ODE = _fc.solver.time_steps_ode")
    lines.append("self.time_steps_ODE = int(time_steps_ODE)")
    lines.append("self._dt_ode_s = problem.dt.value / self.time_steps_ODE")
    lines.append("self._dt_ode_ms = self._dt_ode_s * 1e3  # NEURON wants ms")
    # Scalar conductance factors (e.g. tadj); NaN until _init or
    # update_gating_variables computes them.
    for f in _current_terms(spec)[1]:
        lines.append(f"self._gfac_{f} = dfx.fem.Constant(problem.mesh, float('nan'))")
    return "\n".join(lines)


def _emit_method_init(spec: MechSpec) -> tuple[str, set[str]]:
    """`_init` — allocate STATE Functions, run INITIAL to seed them.

    State Functions are shared by every instance of the mechanism (one
    instance per section under per-section dispatch); each instance seeds
    only the DOFs it owns. Returns the code and the conductance factors
    it sets.
    """
    lines = [
        "    def _init(self):",
        '        """Allocate STATE Functions and run INITIAL block."""',
        "        p = self.problem",
        f'        self._dofs = owned_dofs(self, "{spec.suffix}")',
    ]
    if not spec.states:
        lines.append("        # no STATE variables")
        return "\n".join(lines), set()

    lines.append("        _ix = slice(None) if self._dofs is None else self._dofs")
    for s in spec.states:
        for sfx in ("", "_lhs"):
            fn = f"p._{spec.suffix}_{s}{sfx}"
            lines.append(f"        if getattr(p, '_{spec.suffix}_{s}{sfx}', None) is None:")
            lines.append(f'            {fn} = dfx.fem.Function(p.V); {fn}.name = "{spec.suffix}_{s}{sfx}"')

    factors_set: set[str] = set()
    ion_shared = _ion_shared_names(spec)
    lines.append("")
    # A STATE's value before INITIAL runs, as in NEURON: the ion's initial
    # value for an ion STATE (e.g. cai), else 0.
    for s in spec.states:
        init = f"ion_init_value(p, '{s}')" if s in ion_shared else "0.0"
        lines.append(f"        {s} = {init}")
    if spec.initial_body_ast is not None:
        # Run the INITIAL block as a scalar evaluation at v_init, then
        # broadcast to the per-DOF arrays.
        lines.append("        # Translated INITIAL block (scalar-evaluated at v_init).")
        lines.append("        v = float(p.phi_m_init.value) * 1000.0  # V -> mV")
        # Bring every NMODL PARAMETER into local scope as `<name> =
        # self.<name>` so translated expressions can reference them by
        # bare name. ``celsius`` is special-cased (always in scope even
        # when not declared as a PARAMETER).
        declared_param_names = {p.name for p in spec.parameters}
        if "celsius" not in declared_param_names:
            lines.append("        celsius = self.celsius")
        for p in spec.parameters:
            lines.append(f"        {p.name} = self.{p.name}")
        # Local names (m, h, n) need to exist as scalars before
        # assignment. Translate the INITIAL body — it'll call rates(v)
        # then assign m=minf etc.
        init_lines: list[str] = []
        for line in translate_block(spec.initial_body_ast):
            init_lines.extend(_inline_initial_line(line, spec))
        declared = (
            declared_param_names | _assigned_from_lines(init_lines)
            | set(spec.states) | {"v", "celsius", "rates_out"}
        )
        for name in sorted(_free_variables(init_lines, declared=declared) & ion_shared):
            lines.append(f"        {name} = ion_init_value(p, '{name}')")
        lines.extend(init_lines)
        in_scope = _assigned_from_lines(init_lines) | declared_param_names | {"celsius"}
        for f in _current_terms(spec)[1]:
            if f in in_scope:
                lines.append(f"        self._gfac_{f}.value = as_scalar('{f}', {f})")
                factors_set.add(f)
    # Broadcast to this instance's DOFs.
    for s in spec.states:
        lines.append(f"        p._{spec.suffix}_{s}.x.array[_ix] = float({s})")
        if s in ion_shared:
            lines.append(f"        ion_write(p, '{s}', self._dofs, float({s}))")
    lines.append("        self.sync_lhs_state()")
    return "\n".join(lines), factors_set


def _emit_method_sync_lhs(spec: MechSpec) -> str:
    """`sync_lhs_state` — copy live states into the `_lhs` snapshot that
    `_eval_g_for_ion` reads. Called whenever the LHS matrix is reassembled."""
    lines = [
        "    def sync_lhs_state(self):",
        '        """Refresh the gate snapshot used by the implicit-conductance LHS term."""',
        "        p = self.problem",
    ]
    if not spec.states:
        lines.append("        pass")
        return "\n".join(lines)
    lines.append("        _ix = slice(None) if self._dofs is None else self._dofs")
    for s in spec.states:
        fn = f"p._{spec.suffix}_{s}"
        lines.append(f"        {fn}_lhs.x.array[_ix] = {fn}.x.array[_ix]")
    return "\n".join(lines)


def _emit_method_eval(spec: MechSpec) -> str:
    """`_eval(ion_idx)` — per-ion current contribution as UFL.

    Na/K/Cl currents go to their own ion as ``g * (phi_m - E)``, with E
    either the fixed e<ion> or cgx's Nernst ``ion['E']`` per
    ``reversal_source``. Currents of ions cgx doesn't track (Ca, …) and
    NONSPECIFIC currents are added to ``self.nonspecific_carrier``'s
    current with their own fixed reversal: they carry charge across the
    membrane but don't change any modeled concentration.
    """
    lines = [
        "    def _eval(self, ion_idx):",
        '        """Per-ion membrane channel current density (UFL, A/m²)."""',
        "        p = self.problem",
        "        ion = p.ion_list[ion_idx]",
        "        name = ion['name']",
        "        # cgx per-ion leak (zero out in problem config for exact NMODL semantics)",
        "        g = ion['g_leak']",
        "        I = None",
    ]
    terms = _current_terms(spec)[0]
    params = {p.name for p in spec.parameters}
    native: dict[str, list[tuple[str, str]]] = {}
    for ion, g_expr, evar in terms:
        if ion in _CGX_IONS:
            native.setdefault(ion, []).append((g_expr, evar))
    for ion, items in native.items():
        evar = items[0][1]
        if evar in params:
            e_expr = f"self._{evar}_si"
        else:
            e_expr = (
                f"as_scalar('{evar}', getattr(p, '_{evar}', self.{evar})) * 1e-3 "
                f"if self.reversal_source == 'nmodl_assigned' else ion['E']"
            )
        g_sum = " + ".join(g for g, _ in items)
        lines.append(f"        if name == '{ion}':")
        lines.append(f"            E = {e_expr}")
        lines.append(f"            I = (g + {g_sum}) * (p.phi_m_prev - E)")
    routed = [(g, e) for ion, g, e in terms if ion not in _CGX_IONS]
    if routed:
        lines.append("        if name == self.nonspecific_carrier:")
        lines.append("            I = g * (p.phi_m_prev - ion['E']) if I is None else I")
        for g_expr, evar in routed:
            if evar in params:
                e_expr = f"self._{evar}_si"
            else:
                e_expr = f"as_scalar('{evar}', getattr(p, '_{evar}', self.{evar})) * 1e-3"
            lines.append(f"            I = I + ({g_expr}) * (p.phi_m_prev - {e_expr})")
    lines.append("        return self.zero if I is None else I")
    return "\n".join(lines)


def _emit_method_eval_g(spec: MechSpec) -> str:
    """`_eval_g_for_ion(ion_idx)` — V-gated conductance for ion idx (UFL).

    The conductance whose linear-in-V part goes on the bilinear form's LHS
    when ``problem.use_implicit_g_LHS`` is enabled, routed to ions exactly
    as in `_eval` (Ca / NONSPECIFIC conductances to the carrier ion).
    cgx's ``g_leak`` is excluded; the form adds it separately.

    Reads the ``_lhs`` state snapshot rather than the live states: the
    conductance sits in the matrix, so it must match the matrix even when
    the LHS is reassembled only every N steps (see `sync_lhs_state`).
    """
    lines = [
        "    def _eval_g_for_ion(self, ion_idx):",
        '        """V-gated conductance contribution to ion idx (UFL, S/m²)."""',
        "        p = self.problem",
        "        ion = p.ion_list[ion_idx]",
        "        name = ion['name']",
        "        G = None",
    ]
    terms = _current_terms(spec, "_lhs")[0]
    native: dict[str, list[str]] = {}
    for ion, g_expr, _ in terms:
        if ion in _CGX_IONS:
            native.setdefault(ion, []).append(g_expr)
    for ion, gs in native.items():
        lines.append(f"        if name == '{ion}':")
        lines.append(f"            G = {' + '.join(gs)}")
    routed = [g for ion, g, _ in terms if ion not in _CGX_IONS]
    if routed:
        lines.append("        if name == self.nonspecific_carrier:")
        lines.append(f"            G = ({' + '.join(routed)}) + (self.zero if G is None else G)")
    lines.append("        return self.zero if G is None else G")
    return "\n".join(lines)


def _emit_method_update_gating(spec: MechSpec) -> tuple[str, set[str]]:
    """`update_gating_variables` — vectorized substep on STATE arrays.

    Operates only on the DOFs this instance owns (see `runtime.owned_dofs`).
    Returns the code and the conductance factors it refreshes.
    """
    if not spec.states or spec.derivative_body_ast is None:
        return "", set()

    lines = [
        "    def update_gating_variables(self):",
        '        """Vectorized Rush-Larsen / forward-Euler substep using post-Sympy DERIVATIVE."""',
        "        p = self.problem",
        "        _ix = slice(None) if self._dofs is None else self._dofs",
        "        v = p.phi_m_prev.x.array[_ix] * 1000.0  # V -> mV (NMODL convention)",
        "        dt = self._dt_ode_ms",
    ]

    # Translate the DERIVATIVE body and (if present) any BREAKPOINT
    # assignments that compute ion-shared currents. The BREAKPOINT
    # contributions go in post_loop_lines so they pick up the just-
    # updated STATE values and propagate to `p._ica` etc. for
    # cross-mech communication (cad reads p._ica written by ca, kca
    # reads p._cai written by cad, …).
    deriv_lines = translate_block(spec.derivative_body_ast)
    breakpoint_post_lines = _breakpoint_lines_for_post_loop(spec)

    # Pre-expand procedure calls (e.g. `rates(cai)` →
    # `rates(cai, Ra, Rb, …)` per `_proc_extra_args`) so the
    # free-var detection below sees ALL the names that will appear in
    # the final code. Without this, kwargs added at call-site rewrite
    # time (Ra, Rb, etc.) would be missed and end up undefined at
    # runtime.
    body_for_freevars = _expand_proc_calls_in_lines(
        deriv_lines + breakpoint_post_lines, spec,
    )

    # Add `<param> = self.<param>` lines for any PARAMETER referenced
    # in the body, plus `<name> = p._<name>` for ion-shared variables.
    plumbing_lines = _free_var_plumbing_lines(spec, body_for_freevars)
    lines.extend(plumbing_lines)

    # Split into three buckets, preserving source order within each:
    #   - pre-loop: doesn't reference any STATE → setup that only depends on
    #     v / parameters / ion-shared vars (e.g. `rates(v)`,
    #     `drive_channel = -(10000)*ica/...`).
    #   - in-loop: assigns to a STATE (the cnexp / forward-Euler update).
    #   - post-loop: depends on a STATE but doesn't update one (e.g.
    #     cad.mod's `cai = ca`, which propagates the new shell
    #     concentration to the inter-mech ion-shared variable).
    state_names = set(spec.states)
    setup_lines: list[str] = []
    update_lines: list[str] = []
    post_loop_lines: list[str] = []
    for ln in deriv_lines:
        target = _assignment_target(ln)
        if target in state_names:
            update_lines.append(ln)
        elif _line_references_states(ln, state_names):
            post_loop_lines.append(ln)
        else:
            setup_lines.append(ln)
    # BREAKPOINT-derived ion-current assignments always run after the
    # substep loop (they reference the updated STATE values and use
    # things like `g_X = gbar * m^3 * h`).
    post_loop_lines.extend(breakpoint_post_lines)

    # Setup: e.g. `rates(v)` → call our procedure helper, capture its return dict.
    for ln in setup_lines:
        # Rewrite a bare `rates(v)` (or whatever procedure is called) into a
        # capture: `rates_out = rates(v)` and then unpack into local names.
        proc_name, args_text = _split_call(ln)
        if proc_name and any(p.name == proc_name for p in spec.procedures):
            extra = _proc_extra_args(spec, proc_name)
            full_args = args_text
            if extra:
                full_args = f"{args_text}, " + ", ".join(extra) if args_text else ", ".join(extra)
            lines.append(f"        rates_out = {proc_name}({full_args})")
            for output_name in _proc_output_names(spec, proc_name):
                lines.append(f"        {output_name} = rates_out['{output_name}']")
        else:
            # Detect ion-shared writes: `<ion_var> = <expr>` should also
            # update `p._<ion_var>` so downstream mechs see the new value.
            rewritten = _rewrite_ion_shared_assignment(ln, spec)
            lines.append(f"        {rewritten}")

    # The substep loop: pull current STATE values, apply update, write back.
    state_locals = ", ".join(spec.states)
    state_loc_vars = [f"loc_{s}" for s in spec.states]
    cm_lines = ", ".join(
        f"p._{spec.suffix}_{s}.x.petsc_vec.localForm() as loc_{s}"
        for s in spec.states
    )
    lines.append(f"        with {cm_lines}:")
    lines.append(f"            for _ in range(self.time_steps_ODE):")
    for s in spec.states:
        lines.append(f"                {s} = loc_{s}[_ix]")
    for ln in update_lines:
        lines.append(f"                {ln}")
    for s in spec.states:
        lines.append(f"                loc_{s}[_ix] = {s}")
    # A STATE that is itself an ion variable (CaDynamics_E2's `cai`) is
    # published for the mechanisms that READ it.
    for s in spec.states:
        if s in _ion_shared_names(spec):
            lines.append(f"        ion_write(p, '{s}', self._dofs, {s})")

    # Post-loop: lines that depend on the now-updated STATE values.
    # cad.mod's `cai = ca` lands here, which after ion-shared rewriting
    # also propagates `cai` to `p._cai` so downstream mechs (kca) see the
    # fresh shell-concentration this PDE step.
    for ln in post_loop_lines:
        lines.append(f"        {_rewrite_ion_shared_assignment(ln, spec)}")

    in_scope = _assigned_from_lines(body_for_freevars)
    factors_set: set[str] = set()
    for f in _current_terms(spec)[1]:
        if f in in_scope:
            lines.append(f"        self._gfac_{f}.value = as_scalar('{f}', {f})")
            factors_set.add(f)

    return "\n".join(lines), factors_set


def _expand_proc_calls_in_lines(lines: list[str], spec: MechSpec) -> list[str]:
    """Pre-expand bare procedure calls into the final form they'll take
    (call + capture + unpack), so free-variable detection sees the full
    set of identifiers — including the extra free-var kwargs that the
    procedure-call rewriter adds at emit time.
    """
    out: list[str] = []
    for ln in lines:
        proc_name, args_text = _split_call(ln)
        if proc_name and any(p.name == proc_name for p in spec.procedures):
            extra = _proc_extra_args(spec, proc_name)
            full_args = args_text
            if extra:
                full_args = f"{args_text}, " + ", ".join(extra) if args_text else ", ".join(extra)
            out.append(f"__{proc_name}_out = {proc_name}({full_args})")
            for output_name in _proc_output_names(spec, proc_name):
                out.append(f"{output_name} = __{proc_name}_out['{output_name}']")
        else:
            out.append(ln)
    return out


def _line_references_states(line: str, state_names: set[str]) -> bool:
    """True if `line`'s text contains a STATE-variable name as a token."""
    import re as _re_local
    for s in state_names:
        if _re_local.search(rf"\b{_re_local.escape(s)}\b", line):
            return True
    return False


def _breakpoint_lines_for_post_loop(spec: MechSpec) -> list[str]:
    """Pull BREAKPOINT assignments that compute ion-shared currents.

    M&S's `ca.mod` BREAKPOINT body (post-Sympy):

        LOCAL g_ca_0
        CONDUCTANCE g_ca_0 USEION ca
        g_ca_0 = gca                              # Sympy bookkeeping
        gca = tadj*gbar*m*m*h                     # actual conductance
        ica = (1e-4) * gca * (v - eca)            # ion current — what we want

    We do a backward dataflow walk from the ion-shared writes
    (e.g. `ica = …`), keeping only the lines that transitively
    contribute to those writes. The Sympy CONDUCTANCE bookkeeping
    falls away naturally because `g_ca_0` isn't referenced by any
    ion-shared write. Forward source order is preserved within
    the kept lines, so a downstream line uses the value computed
    by the upstream line in the same iteration.
    """
    if spec.breakpoint_body_ast is None:
        return []
    raw = translate_block(spec.breakpoint_body_ast)
    state_names = set(spec.states)
    deriv_assigned = (
        _collect_assigned_names(spec.derivative_body_ast)
        if spec.derivative_body_ast is not None else set()
    )
    ion_shared = _ion_shared_names(spec)

    # Filter out structurally-uninteresting lines (translator already
    # drops most LOCAL / CONDUCTANCE / SOLVE lines, but be defensive).
    candidate: list[str] = []
    for ln in raw:
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        target = _assignment_target(ln)
        # Lines that re-assign a STATE — the substep loop already
        # updated those. The DERIVATIVE-side computation always wins.
        if target in state_names or target in deriv_assigned:
            continue
        candidate.append(ln)

    # Backward dataflow: seed `needed` with the ion-shared writes,
    # then walk lines in reverse and keep any line whose LHS is in
    # `needed`, expanding `needed` with RHS identifiers as we go.
    needed: set[str] = set()
    for ln in candidate:
        target = _assignment_target(ln)
        if target in ion_shared:
            needed.add(target)
    if not needed:
        return []  # no ion-shared writes — nothing to extract.

    import re as _re_local
    rev_keep: list[str] = []
    for ln in reversed(candidate):
        target = _assignment_target(ln)
        if target not in needed:
            continue
        rev_keep.append(ln)
        # Pull all identifier names from the line into needed (lhs
        # already there; rhs identifiers become required).
        for tok in _re_local.findall(r"\b[A-Za-z_]\w*\b", ln):
            if tok != target:
                needed.add(tok)
    return list(reversed(rev_keep))


# -----------------------------------------------------------------------------
# AST analysis helpers.
# -----------------------------------------------------------------------------


def _collect_local_names(stmt_block) -> set[str]:
    """Names declared in any LocalListStatement in the given block."""
    out: set[str] = set()
    for stmt in stmt_block.statements:
        if stmt.get_node_type_name() == "LocalListStatement":
            for v in stmt.variables:
                # LocalVar.name → Identifier.value (String).value
                try:
                    out.add(v.name.value.value)
                except AttributeError:
                    pass
    return out


def _collect_assigned_names(stmt_block) -> set[str]:
    """Names that appear as the LHS of an assignment in the block."""
    out: set[str] = set()
    for stmt in stmt_block.statements:
        if stmt.get_node_type_name() != "ExpressionStatement":
            continue
        expr = stmt.expression
        # Unwrap WrappedExpression / DiffEqExpression
        while expr.get_node_type_name() in ("WrappedExpression", "DiffEqExpression"):
            expr = expr.expression
        if expr.get_node_type_name() == "BinaryExpression":
            try:
                op_text = expr.op.eval()
            except Exception:
                op_text = ""
            if op_text == "=":
                lhs_text = _nmodl.to_nmodl(expr.lhs).strip()
                out.add(lhs_text)
    return out


def _extract_breakpoint_currents(spec: MechSpec) -> dict[str, str]:
    """From the post-Sympy BREAKPOINT, return {current_var: rhs_expr} text mapping.

    e.g. for hh.mod we get {'gna': 'gnabar*m*m*m*h', 'ina': 'gna*(v-ena)',
    'gk': 'gkbar*n*n*n*n', ...}.
    """
    out: dict[str, str] = {}
    if spec.breakpoint_body_ast is None:
        return out
    for stmt in spec.breakpoint_body_ast.statements:
        if stmt.get_node_type_name() != "ExpressionStatement":
            continue
        expr = stmt.expression
        while expr.get_node_type_name() in ("WrappedExpression", "DiffEqExpression"):
            expr = expr.expression
        if expr.get_node_type_name() != "BinaryExpression":
            continue
        try:
            if expr.op.eval() != "=":
                continue
        except Exception:
            continue
        lhs = _nmodl.to_nmodl(expr.lhs).strip()
        rhs = _nmodl.to_nmodl(expr.rhs).strip()
        out[lhs] = rhs
    return out


_CONDUCTANCE_UNITS = frozenset({"S/cm2", "mho/cm2", "mS/cm2", "pS/um2", "S/m2"})


def _conductance_density_param(spec: MechSpec, tokens: list[str]) -> str | None:
    """The PARAMETER in a conductance product that carries the density units.

    Prefers a PARAMETER declared in conductance-density units; falls back
    to the first PARAMETER in the product.
    """
    params = {p.name: p for p in spec.parameters}
    in_expr = [t for t in tokens if t in params]
    for t in in_expr:
        if (params[t].units or "").replace(" ", "") in _CONDUCTANCE_UNITS:
            return t
    return in_expr[0] if in_expr else None


def _conductance_ufl(
    spec: MechSpec, gating_expr: str, state_suffix: str = "",
) -> tuple[str, list[str]]:
    """Translate a BREAKPOINT conductance product into a UFL expression.

    ``tadj*gbar*m^3*h`` becomes
    ``self._gfac_tadj*self._gbar_si*p._na_m**3*p._na_h``. STATEs map to
    the shared state Functions, the density PARAMETER to its SI value,
    other PARAMETERs to their raw value, and any remaining name (an
    ASSIGNED scalar such as ``tadj``) to a ``self._gfac_<name>`` Constant
    that `_init` / `update_gating_variables` keep current. Returns the
    expression and the list of those factor names.
    """
    if re.search(r"\b[A-Za-z_]\w*\s*\(", gating_expr):
        raise NotImplementedError(
            f"{spec.suffix}.mod: function call in conductance expression "
            f"{gating_expr!r} is not supported by codegen."
        )
    tokens = re.findall(r"\b[A-Za-z_]\w*\b", gating_expr)
    density = _conductance_density_param(spec, tokens)
    if density is None:
        raise NotImplementedError(
            f"{spec.suffix}.mod: no conductance-density PARAMETER found in "
            f"conductance expression {gating_expr!r}."
        )
    params = {p.name for p in spec.parameters}
    states = set(spec.states)
    factors: list[str] = []

    def sub(m: re.Match) -> str:
        tok = m.group(0)
        if tok in states:
            return f"p._{spec.suffix}_{tok}{state_suffix}"
        if tok == density:
            return f"self._{tok}_si"
        if tok in params:
            return f"self.{tok}"
        if tok not in factors:
            factors.append(tok)
        return f"self._gfac_{tok}"

    expr = re.sub(r"\b[A-Za-z_]\w*\b", sub, gating_expr).replace("^", "**")
    return expr, factors


# NEURON's default reversal potentials (mV) when a script never sets them.
_NEURON_DEFAULT_REVERSAL_MV = {"na": 50.0, "k": -77.0, "ca": 132.4579341637009}

# Ions the vendored cgx KNP-EMI problem tracks as concentration fields.
# Currents of any other ion (Ca, …) and NONSPECIFIC currents are carried
# by `self.nonspecific_carrier` with their own fixed reversal potential.
_CGX_IONS = frozenset({"Na", "K", "Cl"})


def _current_terms(
    spec: MechSpec, state_suffix: str = "",
) -> tuple[list[tuple[str | None, str, str]], list[str]]:
    """Ohmic membrane currents written in BREAKPOINT, as UFL pieces.

    Each ``i = [k*] g*(v - e)`` assignment for a USEION WRITE current or a
    NONSPECIFIC_CURRENT yields ``(ion, g_expr, e)``: the capitalized ion
    name (None for nonspecific), the UFL conductance (see
    `_conductance_ufl`; ``g`` may be a BREAKPOINT variable or a bare
    PARAMETER such as hh.mod's ``gl``), and the reversal variable name.
    A leading numeric factor (M&S's ``(1e-4)``) is a NEURON unit
    conversion and is dropped. Returns the terms and the scalar factors
    they use.
    """
    bp = _extract_breakpoint_currents(spec)
    params = {p.name for p in spec.parameters}
    writes = [(ion.name.capitalize(), w) for ion in spec.ions for w in ion.write]
    writes += [(None, w) for w in spec.nonspecific_currents]
    terms: list[tuple[str | None, str, str]] = []
    factors: list[str] = []
    for ion, write_var in writes:
        if write_var not in bp:
            continue
        m = re.search(r"(\w+)\s*\*\s*\(\s*v\s*-\s*(\w+)\s*\)", bp[write_var])
        if not m:
            continue
        gvar, evar = m.groups()
        gating_expr = bp.get(gvar, gvar if gvar in params else None)
        if gating_expr is None:
            continue
        expr, fs = _conductance_ufl(spec, gating_expr, state_suffix)
        terms.append((ion, expr, evar))
        factors.extend(f for f in fs if f not in factors)
    return terms, factors


def _reversal_kwargs(spec: MechSpec) -> dict[str, str]:
    """``{e<ion>: ion}`` reversal variables that become constructor kwargs:
    those of the mech's current terms that aren't PARAMETERs."""
    params = {p.name for p in spec.parameters}
    out: dict[str, str] = {}
    for ion, _, evar in _current_terms(spec)[0]:
        if ion is not None and evar not in params:
            out[evar] = ion.lower()
    return out


def _has_native_reversal_choice(spec: MechSpec) -> bool:
    params = {p.name for p in spec.parameters}
    return any(
        ion in _CGX_IONS and evar not in params
        for ion, _, evar in _current_terms(spec)[0]
    )


def _has_routed_currents(spec: MechSpec) -> bool:
    return any(ion not in _CGX_IONS for ion, _, _ in _current_terms(spec)[0])


def _proc_output_names(spec: MechSpec, proc_name: str) -> list[str]:
    """Output names for the named procedure (sorted; matches what the
    generated procedure helper returns).

    Includes names synthesized by the cross-procedure-call rewrite
    (e.g. trates calls rates → trates re-exports rates' outputs).
    """
    proc = next((p for p in spec.procedures if p.name == proc_name), None)
    if proc is None:
        return []
    locals_set = _collect_local_names(proc.body_ast)
    assigned = _collect_assigned_names(proc.body_ast)
    body_lines = translate_block(proc.body_ast)
    body_lines = _rewrite_cross_procedure_calls(
        body_lines, spec, self_name=proc_name, _raw_lookup=True,
    )
    rewrite_assigned = _assigned_from_lines(body_lines)
    return sorted(
        name for name in (assigned | rewrite_assigned)
        if name not in locals_set and not name.startswith("__")
    )


def _ion_shared_names(spec: MechSpec) -> set[str]:
    """Return all NEURON ion-shared variable names this mech references.

    NMODL `USEION X READ a, b WRITE c` declares that `a, b, c` are
    cross-mech variables shared via the ion `X`. Plus the conventional
    names `i<ion>`, `e<ion>`, `<ion>i`, `<ion>o` are always shared
    across mechs that USEION the same ion.
    """
    out: set[str] = set()
    for ion in spec.ions:
        out.update(ion.read)
        out.update(ion.write)
        # Conventional names by pattern. Use the ion name (e.g. "ca", "k")
        # to derive `ica`, `eca`, `cai`, `cao` etc.
        n = ion.name
        out.update({f"i{n}", f"e{n}", f"{n}i", f"{n}o"})
    return out


def _free_var_plumbing_lines(spec: MechSpec, body_lines: list[str]) -> list[str]:
    """Bring free variables into local scope before the body runs.

    Returns a list of `        <name> = <source>` lines (each prefixed
    with the function-body indent of 8 spaces). Routes:
      - Ion-shared NMODL vars (`ica`, `cai`, `eca`, `ek`, `ena`, …) →
        `getattr(p, '_<name>', 0.0)`. Takes precedence over PARAMETER
        even if the .mod file declared the same name there (NMODL
        allows that — `cai (mM)` in PARAMETER is just declaring units;
        the live value comes from the ion).
      - `FARADAY` (NMODL UNITS constant) → `96485.0` (C/mol)
      - PARAMETERs (incl. `celsius`) → `self.<name>`. Skips a few
        NEURON-system names (`v`, `t`, `dt`) that the surrounding
        emitter already binds to the right thing (membrane voltage,
        sim time, ODE substep dt).
    Anything not matched is left as a bare reference — it'll
    AttributeError at runtime, signaling a real codegen gap.
    """
    declared = set()  # nothing declared yet at function start
    free = _free_variables(body_lines, declared=declared)
    param_names = {p.name for p in spec.parameters}
    ion_shared = _ion_shared_names(spec)

    # NEURON-system names that the surrounding emitter has already set
    # (or that have special meaning we don't want PARAMETER to override).
    nrn_system_names = {"v", "t", "dt"}

    out: list[str] = []
    for name in sorted(free):
        if name in nrn_system_names:
            continue  # surrounding scope already binds it
        if name in ion_shared:
            # Ion-shared takes precedence over PARAMETER even if the
            # .mod file declares both (NMODL-isms — see `cai (mM)`
            # in M&S kca.mod's PARAMETER block).
            out.append(f"        {name} = ion_read(p, '{name}', self._dofs)")
        elif name in param_names:
            out.append(f"        {name} = self.{name}")
        elif name == "celsius":
            out.append(f"        {name} = self.{name}")
        elif name == "FARADAY":
            out.append(f"        {name} = 96485.0  # C/mol")
    return out


def _rewrite_ion_shared_assignment(line: str, spec: MechSpec) -> str:
    """If `line` assigns to a NMODL ion-shared name, also propagate to
    `p._<name>` (at this instance's DOFs) so downstream mechs see the
    new value.

    Example: cad.mod's `cai = ca` becomes:
        cai = ca; ion_write(p, 'cai', self._dofs, cai)
    Compound expression so the local name still has the value (other
    code in the body may reference it).
    """
    import re as _re_local
    m = _re_local.match(r"^(\s*)([A-Za-z_]\w*)\s*=\s*(.+)$", line)
    if not m:
        return line
    indent, target, rhs = m.group(1), m.group(2), m.group(3)
    if target not in _ion_shared_names(spec):
        return line
    return f"{indent}{target} = {rhs}; ion_write(p, '{target}', self._dofs, {target})"


def _assigned_from_lines(body_lines: list[str]) -> set[str]:
    """Extract LHS names from `<name> = …` lines (synthesized assigns
    that the AST scan in `_collect_assigned_names` doesn't see)."""
    out: set[str] = set()
    for ln in body_lines:
        m = re.match(r"^\s*([A-Za-z_][A-Za-z_0-9]*)\s*=\s*", ln)
        if m:
            out.add(m.group(1))
    return out


def _proc_extra_args(spec: MechSpec, proc_name: str) -> list[str]:
    """Free-variable args for the named procedure (sorted, matches signature).

    Mirrors the logic in `_emit_procedure` so callers (DERIVATIVE /
    INITIAL emitters) match the procedure's actual signature, including
    args that get added because the procedure body calls another
    procedure (cross-procedure rewrite).

    `_raw_lookup=True` is used internally by the rewrite to break the
    recursion that would otherwise occur (rewrite of A consults B's
    extras, B's extras post-rewrite consult A's extras, …).
    """
    proc = next((p for p in spec.procedures if p.name == proc_name), None)
    if proc is None:
        return []
    locals_set = _collect_local_names(proc.body_ast)
    assigned = _collect_assigned_names(proc.body_ast)
    body_lines = translate_block(proc.body_ast)
    body_lines = _rewrite_cross_procedure_calls(
        body_lines, spec, self_name=proc_name, _raw_lookup=True,
    )
    rewrite_assigned = _assigned_from_lines(body_lines)
    declared = locals_set | assigned | rewrite_assigned | set(proc.args)
    declared -= _read_before_assigned(body_lines, (assigned | rewrite_assigned) - locals_set - set(proc.args))
    return sorted(_free_variables(body_lines, declared=declared))


def _raw_proc_extra_args(spec: MechSpec, proc_name: str) -> list[str]:
    """Free-variable args from a procedure's RAW (pre-rewrite) body.

    Used inside `_rewrite_cross_procedure_calls` to avoid recursion
    when the rewrite itself queries what extras a called procedure
    needs. Misses transitive cross-procedure args (procedure A calls
    B which calls C — A's call to B will pass B's raw extras, not B's
    post-rewrite extras). For the channels we care about (M&S et al.)
    procedures are typically called once-deep, so this is fine.
    """
    proc = next((p for p in spec.procedures if p.name == proc_name), None)
    if proc is None:
        return []
    locals_set = _collect_local_names(proc.body_ast)
    assigned = _collect_assigned_names(proc.body_ast)
    body_lines = translate_block(proc.body_ast)
    declared = locals_set | assigned | set(proc.args)
    declared -= _read_before_assigned(body_lines, assigned - locals_set - set(proc.args))
    return sorted(_free_variables(body_lines, declared=declared))


def _raw_proc_output_names(spec: MechSpec, proc_name: str) -> list[str]:
    """Outputs from a procedure's RAW (pre-rewrite) body. See
    `_raw_proc_extra_args` for the rationale on the raw vs post-rewrite
    distinction."""
    proc = next((p for p in spec.procedures if p.name == proc_name), None)
    if proc is None:
        return []
    locals_set = _collect_local_names(proc.body_ast)
    assigned = _collect_assigned_names(proc.body_ast)
    return sorted(
        name for name in assigned
        if name not in locals_set and not name.startswith("__")
    )


def _rewrite_cross_procedure_calls(
    body_lines: list[str], spec: MechSpec, *, self_name: str,
    _raw_lookup: bool = False,
) -> list[str]:
    """Rewrite bare cross-procedure call statements to plumb extra args
    AND capture+unpack the called procedure's return dict.

    NMODL PROCEDUREs communicate via shared ASSIGNED variables — when
    proc A calls proc B, B's writes to ASSIGNED vars are visible to A's
    caller. In our Python emission, procedures return dicts. So when A
    has a bare `B(args)` call, we expand it to::

        __B_out = B(args, <extra-free-vars>)
        out_var_1 = __B_out['out_var_1']
        out_var_2 = __B_out['out_var_2']
        …

    so that A's body now assigns out_var_*, and A's own free-var detector
    picks them up as ASSIGNED. A's return dict will then forward those
    values to A's caller, mirroring NMODL's transitive ASSIGNED semantics.

    Only bare-statement calls are rewritten (the call must be the entire
    line, possibly with leading whitespace). Calls embedded in larger
    expressions are left alone — they'd need a different rewrite shape.
    """
    out = []
    proc_info: dict[str, tuple[list[str], list[str]]] = {}
    extra_fn = _raw_proc_extra_args if _raw_lookup else _proc_extra_args
    output_fn = _raw_proc_output_names if _raw_lookup else _proc_output_names
    for p in spec.procedures:
        if p.name == self_name:
            continue
        proc_info[p.name] = (
            extra_fn(spec, p.name),
            output_fn(spec, p.name),
        )
    for line in body_lines:
        replaced = False
        for pn, (extra, outputs) in proc_info.items():
            pattern = re.compile(
                rf"^(?P<indent>\s*){re.escape(pn)}\s*\((?P<inner>[^()]*)\)\s*$"
            )
            m = pattern.match(line)
            if not m:
                continue
            indent = m.group("indent")
            inner = m.group("inner").strip()
            full_args = inner
            if extra:
                if inner:
                    full_args = f"{inner}, {', '.join(extra)}"
                else:
                    full_args = ", ".join(extra)
            out.append(f"{indent}__{pn}_out = {pn}({full_args})")
            for o in outputs:
                out.append(f"{indent}{o} = __{pn}_out['{o}']")
            replaced = True
            break
        if not replaced:
            out.append(line)
    return out


# `re` is imported lazily here to keep the top of the file lean; it's used
# elsewhere via _re alias too. Keep this tied to the rewrite helper.
import re


# Names that should never be considered free variables (Python keywords,
# numpy aliases, NMODL operators we leave alone, helpers we emit, our own
# function calls). Anything not here and not declared in the body is a
# free variable that must be supplied by the caller.
_NOT_FREE_VARS = frozenset({
    "np", "self", "True", "False", "None",
    "and", "or", "not", "is", "in", "if", "else", "elif",
    "for", "while", "return", "pass", "with", "as", "def", "class",
})

import re as _re

def _free_variables(body_lines: list[str], *, declared: set[str]) -> set[str]:
    """Return identifier names appearing in `body_lines` but not in `declared`.

    Used to detect NMODL GLOBALs (celsius, dt, etc.) referenced inside a
    PROCEDURE body but not assigned or declared LOCAL — they must become
    explicit args to the generated helper.
    """
    seen: set[str] = set()
    for ln in body_lines:
        for tok in _re.findall(r"\b[A-Za-z_][A-Za-z_0-9]*\b", ln):
            if tok in declared or tok in _NOT_FREE_VARS:
                continue
            if tok.isdigit():
                continue
            seen.add(tok)
    # Strip names that are immediately followed by `(` — function calls
    # we emit at module level (vtrap, rates) or builtins. We require the
    # caller to pass *values*, not function references.
    callable_names: set[str] = set()
    for ln in body_lines:
        for m in _re.finditer(r"\b([A-Za-z_][A-Za-z_0-9]*)\s*\(", ln):
            callable_names.add(m.group(1))
    return seen - callable_names


def _read_before_assigned(body_lines: list[str], names: set[str]) -> set[str]:
    """Names from `names` that the body reads before it first assigns them.

    A PROCEDURE that updates an outer variable in place (Hay's Ca_HVA:
    ``if (v == -27) { v = v + 0.0001 }``) needs it passed in as well as
    returned; otherwise the generated helper reads an unbound local.
    """
    done: set[str] = set()
    out: set[str] = set()
    for ln in body_lines:
        m = _re.match(r"^\s*(\w+)\s*=(?!=)(.*)$", ln)
        rhs = m.group(2) if m else ln
        for tok in _re.findall(r"\b[A-Za-z_][A-Za-z_0-9]*\b", rhs):
            if tok in names and tok not in done:
                out.add(tok)
        if m:
            done.add(m.group(1))
    return out


def _assignment_target(line: str) -> str | None:
    """Best-effort: extract the LHS of a simple Python `<name> = ...` line."""
    import re
    m = re.match(r"^\s*(\w+)\s*=\s*", line)
    return m.group(1) if m else None


def _split_call(line: str) -> tuple[str | None, str]:
    """If `line` is a bare `name(args)` call, return (name, args_text).
    Otherwise (None, '')."""
    import re
    m = re.match(r"^\s*(\w+)\s*\((.*)\)\s*$", line.strip())
    return (m.group(1), m.group(2)) if m else (None, "")


def _inline_initial_line(line: str, spec: MechSpec) -> list[str]:
    """Convert a translated INITIAL line for use inside `_init`.

    Bare procedure calls like `rates(v)` get rewritten to capture the
    return dict and unpack outputs as locals, mirroring NMODL semantics.
    Other lines (assignments) pass through unchanged.
    """
    proc_name, args_text = _split_call(line)
    if proc_name and any(p.name == proc_name for p in spec.procedures):
        extra = _proc_extra_args(spec, proc_name)
        full_args = args_text
        if extra:
            full_args = f"{args_text}, " + ", ".join(extra) if args_text else ", ".join(extra)
        out = [f"        rates_out = {proc_name}({full_args})"]
        for output_name in _proc_output_names(spec, proc_name):
            out.append(f"        {output_name} = rates_out['{output_name}']")
        return out
    return [f"        {line}"]


# -----------------------------------------------------------------------------
# Misc helpers.
# -----------------------------------------------------------------------------


def _class_name_for(suffix: str) -> str:
    """`hh` → `HHGenerated`, `pas` → `PasGenerated`, etc."""
    return suffix[0].upper() + suffix[1:] + "Generated"


def _si_factor_for_unit(units: str | None) -> float:
    """Multiplicative factor to convert NEURON units to SI.

    Returns 1.0 if we don't have a specific conversion (caller treats it
    as already-SI). Recognized:
      S/cm2 → S/m²:  ×1e4
      mV    → V:     ×1e-3
      ms    → s:     ×1e-3
      mA/cm2 → A/m²: ×10
    """
    if not units:
        return 1.0
    u = units.strip().replace(" ", "")
    table = {
        "S/cm2": 1e4,
        "mho/cm2": 1e4,
        # pS/µm² = 1e-12 S / 1e-12 m² = 1 S/m² — explicit so it's documented.
        "pS/um2": 1.0,
        "mV": 1e-3,
        "ms": 1e-3,
        "mA/cm2": 10.0,
    }
    return table.get(u, 1.0)
