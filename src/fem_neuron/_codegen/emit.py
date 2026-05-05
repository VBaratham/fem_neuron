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
    out_path.write_text(emit_python(spec, source_path))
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

        from CGx.KNPEMI.KNPEMIx_ionic_model import IonicModel''')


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

    init_block = _emit_method_init(spec)
    eval_block = _emit_method_eval(spec)
    eval_g_block = _emit_method_eval_g(spec)
    update_block = _emit_method_update_gating(spec)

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
    parts = ["self", "problem", "*", "tags=None"]
    declared_param_names = {p.name for p in spec.parameters}
    for p in spec.parameters:
        default = p.default if p.default is not None else 0.0
        parts.append(f"{p.name}={default}")
    if spec.nonspecific_currents:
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
    if spec.nonspecific_currents:
        lines.append("self.nonspecific_carrier = nonspecific_carrier")
    declared_param_names = {p.name for p in spec.parameters}
    if "celsius" not in declared_param_names:
        lines.append("self.celsius = float(celsius)")
    # time_steps_ODE: if caller didn't set it, fall back to config.solver.
    lines.append("if time_steps_ODE is None:")
    lines.append("    from fem_neuron.config import config as _fc")
    lines.append("    time_steps_ODE = _fc.solver.time_steps_ode")
    lines.append("self.time_steps_ODE = int(time_steps_ODE)")
    lines.append("self._dt_ode_s = problem.dt.value / self.time_steps_ODE")
    lines.append("self._dt_ode_ms = self._dt_ode_s * 1e3  # NEURON wants ms")
    return "\n".join(lines)


def _emit_method_init(spec: MechSpec) -> str:
    """`_init` — allocate STATE Functions, run INITIAL to seed them."""
    lines = [
        "    def _init(self):",
        '        """Allocate STATE Functions and run INITIAL block."""',
        "        p = self.problem",
    ]
    if not spec.states:
        lines.append("        # no STATE variables")
        return "\n".join(lines)

    for s in spec.states:
        lines.append(f'        p._{spec.suffix}_{s} = dfx.fem.Function(p.V); p._{spec.suffix}_{s}.name = "{spec.suffix}_{s}"')

    if spec.initial_body_ast is not None:
        # Run the INITIAL block as a scalar evaluation at v_init, then
        # broadcast to the per-DOF arrays.
        lines.append("")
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
        for line in translate_block(spec.initial_body_ast):
            lines.extend(_inline_initial_line(line, spec))
        # Broadcast to the arrays.
        for s in spec.states:
            lines.append(f"        p._{spec.suffix}_{s}.x.array[:] = float({s})")
    return "\n".join(lines)


def _emit_method_eval(spec: MechSpec) -> str:
    """`_eval(ion_idx)` — per-ion current contribution as UFL.

    Routes voltage-gated currents through their declared ion (USEION na
    WRITE ina → Na current = gnabar * <gating> * (phi_m - ENa)) and
    NONSPECIFIC currents through ``self.nonspecific_carrier`` (default
    Cl).
    """
    lines = [
        "    def _eval(self, ion_idx):",
        '        """Per-ion membrane channel current density (UFL, A/m²)."""',
        "        p = self.problem",
        "        ion = p.ion_list[ion_idx]",
        "        name = ion['name']",
        "        # cgx per-ion leak (zero out in problem config for exact NMODL semantics)",
        "        g = ion['g_leak']",
    ]

    # Map ion-name → list of UFL expressions for voltage-gated conductance contribs.
    # We extract from the BREAKPOINT block: assignments like `ina = gna*(v-ena)`
    # tell us which gnar→ion current goes where. Simpler: walk the BREAKPOINT
    # for assignments `<i_var> = <expr>` and the spec.ions tells us i_var → ion.
    bp_currents = _extract_breakpoint_currents(spec)
    for ion in spec.ions:
        for write_var in ion.write:
            if write_var in bp_currents:
                # Express the channel-current as g_<chan> * (phi_m - E_ion)
                # using the post-Sympy CONDUCTANCE hint forms from BREAKPOINT.
                gating_expr = _gating_expr_for_ion(spec, ion.name, bp_currents[write_var])
                if gating_expr is not None:
                    si_param_name = _si_param_for_gating(spec, gating_expr)
                    cap_ion = ion.name.capitalize()
                    lines.append(f"        if name == '{cap_ion}':")
                    states_expr = " * ".join(f"p._{spec.suffix}_{s}" for s in _states_in_gating(spec, gating_expr))
                    lines.append(f"            g = g + {si_param_name} * {states_expr}")
                    lines.append("            return g * (p.phi_m_prev - ion['E'])")
    # Nonspecific current routed through nonspecific_carrier.
    if spec.nonspecific_currents:
        # Use first nonspecific current's params (gl, el).
        # Heuristic: find PARAMETERs gl and el in spec.parameters; use _gl_si and _el_si.
        gl_si = "self._gl_si" if any(p.name == "gl" for p in spec.parameters) else "0.0"
        el_si = "self._el_si" if any(p.name == "el" for p in spec.parameters) else "0.0"
        lines.append("        if name == self.nonspecific_carrier:")
        lines.append(f"            return g * (p.phi_m_prev - ion['E']) + {gl_si} * (p.phi_m_prev - {el_si})")
    lines.append("        return self.zero")
    return "\n".join(lines)


def _emit_method_eval_g(spec: MechSpec) -> str:
    """`_eval_g_for_ion(ion_idx)` — V-gated conductance for ion idx (UFL).

    Returns ONLY the gating-modulated conductance contribution this
    channel makes to ion ``idx`` — i.e. the ``gbar * states_product``
    term whose linear-in-V part should go on the bilinear form's LHS
    when ``problem.use_implicit_g_LHS`` is enabled. Leak (``g_leak``)
    and nonspecific currents are excluded (they're slow-varying and
    keep explicit treatment via ``_eval``); only the rapidly-varying
    Na/K-style gating conductances need linearization to bound AP
    transients. Returns ``self.zero`` for ions this channel doesn't
    write to.
    """
    lines = [
        "    def _eval_g_for_ion(self, ion_idx):",
        '        """V-gated conductance contribution to ion idx (UFL, S/m²)."""',
        "        p = self.problem",
        "        ion = p.ion_list[ion_idx]",
        "        name = ion['name']",
    ]
    bp_currents = _extract_breakpoint_currents(spec)
    for ion in spec.ions:
        for write_var in ion.write:
            if write_var in bp_currents:
                gating_expr = _gating_expr_for_ion(spec, ion.name, bp_currents[write_var])
                if gating_expr is not None:
                    si_param_name = _si_param_for_gating(spec, gating_expr)
                    cap_ion = ion.name.capitalize()
                    states_expr = " * ".join(
                        f"p._{spec.suffix}_{s}"
                        for s in _states_in_gating(spec, gating_expr)
                    )
                    lines.append(f"        if name == '{cap_ion}':")
                    lines.append(f"            return {si_param_name} * {states_expr}")
    lines.append("        return self.zero")
    return "\n".join(lines)


def _emit_method_update_gating(spec: MechSpec) -> str:
    """`update_gating_variables` — vectorized substep on STATE arrays."""
    if not spec.states or spec.derivative_body_ast is None:
        return ""

    lines = [
        "    def update_gating_variables(self):",
        '        """Vectorized Rush-Larsen / forward-Euler substep using post-Sympy DERIVATIVE."""',
        "        p = self.problem",
        "        v = p.phi_m_prev.x.array * 1000.0  # V -> mV (NMODL convention)",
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
        lines.append(f"                {s} = loc_{s}[:]")
    for ln in update_lines:
        lines.append(f"                {ln}")
    for s in spec.states:
        lines.append(f"                loc_{s}[:] = {s}")

    # Post-loop: lines that depend on the now-updated STATE values.
    # cad.mod's `cai = ca` lands here, which after ion-shared rewriting
    # also propagates `p._cai = cai` so downstream mechs (kca) see the
    # fresh shell-concentration this PDE step.
    for ln in post_loop_lines:
        lines.append(f"        {_rewrite_ion_shared_assignment(ln, spec)}")

    return "\n".join(lines)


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


def _gating_expr_for_ion(spec: MechSpec, ion_name: str, write_var_rhs: str) -> str | None:
    """Given the rhs of e.g. `ina = gna*(v-ena)` or `ina = (1e-4)*gna*(v-ena)`,
    find the conductance var (`gna`) and return its rhs from BREAKPOINT
    (e.g. `gnabar*m*m*m*h`).

    NMODL allows leading numeric/unit-fudge factors before the gating
    variable — e.g. M&S 1996 channels emit `(1e-4) * gna * (v - ena)`.
    Match the LAST identifier before `*(v` to handle both forms.
    """
    bp = _extract_breakpoint_currents(spec)
    import re
    # Match "<gvar> * ( v ... )" — the conductance variable is the
    # identifier multiplied by the (v - reversal) factor. Allow any
    # leading product factors. Anchored by `*(\s*v\b` to avoid matching
    # an outer parenthesized factor like `(1e-4)`.
    m = re.search(r"(\w+)\s*\*\s*\(\s*v\b", write_var_rhs)
    if not m:
        return None
    gvar = m.group(1)
    return bp.get(gvar)


def _si_param_for_gating(spec: MechSpec, gating_expr: str) -> str:
    """Given a gating expression like `tadj*gbar*m*m*m*h`, find the SI-
    converted conductance-density parameter reference (e.g.
    `self._gbar_si`).

    NMODL gating expressions often include scaling factors like ``tadj``
    (Q10 temperature adjustment) before the actual conductance density
    parameter. Find the first PARAMETER name in the product — that's the
    conductance density (in SI-friendly units like S/cm² or pS/µm²).

    Note: this drops the ``tadj`` factor from the FEM-side current. M&S
    channels at celsius=37, temp=23, q10=2.3 give tadj ≈ 3.16, so this
    is a meaningful undercount. Tracked as a separate codegen-fidelity
    issue.
    """
    tokens = gating_expr.replace("*", " ").split()
    declared_params = {p.name for p in spec.parameters}
    for tok in tokens:
        if tok in declared_params:
            return f"self._{tok}_si"
    return "self.zero"


def _states_in_gating(spec: MechSpec, gating_expr: str) -> list[str]:
    """Return the STATE variable names appearing in a gating expression,
    counted with multiplicity (e.g. `m*m*m*h` → ['m','m','m','h'])."""
    out: list[str] = []
    for tok in gating_expr.replace("*", " ").split():
        if tok in spec.states:
            out.append(tok)
    return out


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
            out.append(f"        {name} = getattr(p, '_{name}', 0.0)")
        elif name in param_names:
            out.append(f"        {name} = self.{name}")
        elif name == "celsius":
            out.append(f"        {name} = self.{name}")
        elif name == "FARADAY":
            out.append(f"        {name} = 96485.0  # C/mol")
    return out


def _rewrite_ion_shared_assignment(line: str, spec: MechSpec) -> str:
    """If `line` assigns to a NMODL ion-shared name, also propagate to
    `p._<name>` so downstream mechs see the new value.

    Example: cad.mod's `cai = ca` becomes:
        cai = ca; p._cai = cai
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
    return f"{indent}{target} = {rhs}; p._{target} = {target}"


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
