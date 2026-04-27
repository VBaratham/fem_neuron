"""NMODL → Python statement/expression translator.

Walks AST statement nodes from a post-Sympy NMODL parse and emits
Python source lines suitable for inclusion in a generated `IonicModel`
subclass.

Scope (M6 first slice — covers `hh.mod` and Mainen-Sejnowski-style
mechs): handles ExpressionStatement (assignments, bare calls, SOLVE),
IfStatement (translates to `np.where` when both branches assign the
same target — fits NMODL's "function with branches" idiom), and
strips no-op metadata (LOCAL, TABLE, UNITSOFF, ConductanceHint, …).
KINETIC blocks are out of scope here — they get rewritten to ODE
systems by `KineticBlockVisitor` before reaching the translator.
"""

from __future__ import annotations

import re
from typing import Iterable

from neuron import nmodl as _nmodl
from neuron.nmodl import ast as _ast


# NMODL builtins that correspond to numpy functions, sometimes under a
# different name. Anything not in this map is left unchanged — user-
# defined PROCEDUREs and FUNCTIONs are referenced as bare names so they
# can resolve to the helper methods we emit alongside them.
_BUILTIN_FN_MAP = {
    "exp": "np.exp",
    "log": "np.log",
    "log10": "np.log10",
    "sin": "np.sin",
    "cos": "np.cos",
    "tan": "np.tan",
    "sqrt": "np.sqrt",
    "fabs": "np.abs",
    "abs": "np.abs",
    "pow": "np.power",
}

# Statements we discard outright when translating a block.
_SKIP_STATEMENT_TYPES = frozenset({
    "LocalListStatement",
    "TableStatement",
    "UnitState",
    "ConductanceHint",
    "Independent",
})


# -----------------------------------------------------------------------------
# Expression translation.
# -----------------------------------------------------------------------------


def translate_expression(nmodl_src: str) -> str:
    """Translate one NMODL expression text to a Python expression text.

    Pure string-level rewrite: NMODL ^ → Python **, builtin math fn names
    prefixed with `np.`, NMODL unit annotations like `10 (degC)` stripped
    (NMODL allows `<number> (unit)` to assert dimensions; in Python land
    this would parse as a function call). User-defined identifiers are
    untouched.
    """
    s = nmodl_src.strip()
    # Strip NMODL unit annotations: `<number><opt-space>(<unit>)` → number.
    # Lookbehind ensures we only strip after numeric literals (so we don't
    # eat real function calls like `exp(v)` or `vtrap(x, y)`).
    s = re.sub(
        r"(?<![\w.])(\d+(?:\.\d+)?(?:[eE]-?\d+)?)\s*\(([A-Za-z][A-Za-z/0-9]*)\)",
        r"\1",
        s,
    )
    # ^ is exponentiation in NMODL, XOR in Python — must rewrite first
    # (before we touch math-fn identifier substitution, which also runs
    # against the raw string).
    s = s.replace("^", "**")
    # Replace each builtin function name when it appears followed by `(`
    # (i.e. used as a call, not as a regular identifier). The negative
    # lookbehind `(?<!\.)` skips names already qualified with a dot —
    # otherwise `fabs` → `np.abs` then `abs` → `np.abs` re-rewrites the
    # second token, yielding `np.np.abs`.
    for nmodl_name, py_name in _BUILTIN_FN_MAP.items():
        s = re.sub(rf"(?<!\.)\b{nmodl_name}\b\s*\(", f"{py_name}(", s)
    return s


# -----------------------------------------------------------------------------
# Statement translation.
# -----------------------------------------------------------------------------


def translate_block(stmt_block, *, return_target: str | None = None) -> list[str]:
    """Translate a StatementBlock AST node into a flat list of Python lines.

    Returns lines without trailing newlines and without indentation —
    the caller is responsible for indenting into the surrounding class
    body / function body.

    Parameters
    ----------
    return_target : str | None
        If set, assignments to this name are rewritten as `return`. NMODL
        FUNCTION blocks return values by assigning to the function's own
        name; pass the function name here to translate that idiom.
    """
    out: list[str] = []
    for stmt in stmt_block.statements:
        out.extend(translate_statement(stmt))
    if return_target is not None:
        out = [_rewrite_return(line, return_target) for line in out]
    return out


_RETURN_RE_TEMPLATE = r"^(\s*){target}\s*=\s*(.+)$"


def _rewrite_return(line: str, target: str) -> str:
    """Rewrite `target = <expr>` as `return <expr>` (preserving indentation)."""
    m = re.match(_RETURN_RE_TEMPLATE.format(target=re.escape(target)), line)
    if m:
        indent, rhs = m.group(1), m.group(2)
        return f"{indent}return {rhs}"
    return line


def translate_statement(stmt) -> list[str]:
    """Translate one AST statement node into Python source lines."""
    kind = stmt.get_node_type_name()

    if kind in _SKIP_STATEMENT_TYPES:
        return []

    if kind == "ExpressionStatement":
        return _translate_expression_statement(stmt)

    if kind == "IfStatement":
        return _translate_if_statement(stmt)

    # Defensive fallback — generated code stays runnable but flags the
    # statement so a human can decide whether the codegen needs an
    # extension.
    txt = _nmodl.to_nmodl(stmt).strip()
    return [f"# UNHANDLED {kind}: {txt!r}"]


def _translate_expression_statement(stmt) -> list[str]:
    """ExpressionStatement: assignment, bare call, SOLVE, etc.

    The post-Sympy AST often wraps the actual payload in a
    `WrappedExpression` (bare calls) or `DiffEqExpression` (the cnexp
    update statements). We peel those off before dispatching.
    """
    expr = _unwrap_expression(stmt.expression)
    ekind = expr.get_node_type_name()

    if ekind == "BinaryExpression" and _binop_text(expr) == "=":
        target = _nmodl.to_nmodl(expr.lhs).strip()
        rhs = translate_expression(_nmodl.to_nmodl(expr.rhs))
        if target.endswith("'"):
            # NMODL prime-notation `<state>' = <rhs>` — a derivative
            # equation that Sympy's solvers couldn't reduce to closed
            # form (e.g. cad.mod's piecewise-non-linear DERIVATIVE
            # under `derivimplicit`). Emit a forward Euler step. The
            # caller is responsible for having `dt` in scope (the
            # generated `update_gating_variables` declares it from
            # `self._dt_ode_ms`).
            state = target[:-1]
            return [f"{state} = {state} + dt * ({rhs})"]
        return [f"{target} = {rhs}"]

    if ekind in ("Solve", "SolveBlock"):
        # SOLVE states METHOD cnexp — already inlined post-Sympy. Skip.
        return []

    if ekind == "FunctionCall":
        # Bare call statement (e.g. `rates(v)`). Translate the whole
        # expression text and emit it as a statement.
        call_src = _nmodl.to_nmodl(expr).strip()
        return [translate_expression(call_src)]

    txt = _nmodl.to_nmodl(stmt).strip()
    return [f"# UNHANDLED ExpressionStatement<{ekind}>: {txt!r}"]


def _unwrap_expression(expr):
    """Strip `WrappedExpression` / `DiffEqExpression` wrappers if present."""
    while expr.get_node_type_name() in ("WrappedExpression", "DiffEqExpression"):
        expr = expr.expression
    return expr


def _translate_if_statement(stmt) -> list[str]:
    """Translate an NMODL IF/ELSE.

    Special-cases the common "function with branches" idiom: both
    branches consist of one assignment to the same target variable. In
    that case emit ``target = np.where(cond, then_expr, else_expr)`` so
    the result vectorizes — NMODL FUNCTION blocks get called on numpy
    arrays of membrane voltages by the Rush-Larsen substep.
    """
    cond = translate_expression(_nmodl.to_nmodl(stmt.condition))
    then_lines = translate_block(stmt.statement_block) if stmt.statement_block else []
    # `IfStatement.elses` is an `ElseStatement` wrapper around a real
    # statement block — drill in.
    else_node = getattr(stmt, "elses", None)
    if else_node is not None and getattr(else_node, "statement_block", None) is not None:
        else_lines = translate_block(else_node.statement_block)
    else:
        else_lines = []

    # Try the np.where shortcut for two-branch IF/ELSE.
    where_form = _try_np_where(cond, then_lines, else_lines)
    if where_form is not None:
        return where_form

    # Single-branch IF (no ELSE) with one assignment is a clamp pattern
    # (e.g. cad.mod's `if (drive_channel <= 0) { drive_channel = 0 }`).
    # Translate to `target = np.where(cond, then_expr, target)` so the
    # body vectorizes when `target` is a numpy array.
    where_clamp = _try_np_where_single_branch(cond, then_lines, else_lines)
    if where_clamp is not None:
        return where_clamp

    # Fall through to actual Python if/else.
    out = [f"if {cond}:"]
    out.extend(f"    {line}" for line in (then_lines or ["pass"]))
    if else_lines:
        out.append("else:")
        out.extend(f"    {line}" for line in else_lines)
    return out


def _try_np_where(cond: str, then_lines: list[str], else_lines: list[str]) -> list[str] | None:
    """If both branches are a single assignment to the same target, use np.where."""
    if len(then_lines) != 1 or len(else_lines) != 1:
        return None
    t_match = _ASSIGN_RE.match(then_lines[0])
    e_match = _ASSIGN_RE.match(else_lines[0])
    if not (t_match and e_match):
        return None
    if t_match.group("target") != e_match.group("target"):
        return None
    target = t_match.group("target")
    then_expr = t_match.group("rhs")
    else_expr = e_match.group("rhs")
    return [f"{target} = np.where({cond}, {then_expr}, {else_expr})"]


def _try_np_where_single_branch(
    cond: str, then_lines: list[str], else_lines: list[str],
) -> list[str] | None:
    """Single-branch `if (cond) { x = val }` clamp idiom.

    Translates to `x = np.where(cond, val, x)` — keeps `x` unchanged
    where the condition fails, applies the new value where it holds.
    Vectorizes correctly when `x` is a numpy array (which an inline
    `if` doesn't).
    """
    if else_lines or len(then_lines) != 1:
        return None
    t_match = _ASSIGN_RE.match(then_lines[0])
    if not t_match:
        return None
    target = t_match.group("target")
    then_expr = t_match.group("rhs")
    return [f"{target} = np.where({cond}, {then_expr}, {target})"]


_ASSIGN_RE = re.compile(r"^(?P<target>\w+)\s*=\s*(?P<rhs>.+)$")


# -----------------------------------------------------------------------------
# AST utilities.
# -----------------------------------------------------------------------------


def _binop_text(binexpr) -> str:
    """Return the operator string for a BinaryExpression AST node."""
    op = binexpr.op
    # nmodl's BinaryOperator wraps an enum; .eval() returns the symbol.
    if hasattr(op, "eval"):
        try:
            return op.eval()
        except Exception:
            pass
    txt = _nmodl.to_nmodl(op).strip() if hasattr(op, "get_node_type_name") else str(op)
    return txt


# -----------------------------------------------------------------------------
# Public convenience: indented body emitter.
# -----------------------------------------------------------------------------


def indented_lines(lines: Iterable[str], spaces: int) -> list[str]:
    """Helper: prefix each line with `spaces` of indentation."""
    pad = " " * spaces
    return [(pad + line) if line else line for line in lines]
