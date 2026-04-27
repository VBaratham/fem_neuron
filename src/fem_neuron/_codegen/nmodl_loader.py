"""Thin wrapper around `neuron.nmodl` for parsing NMODL `.mod` files.

NEURON 9.0.1 ships the BBP nmodl Python bindings as `neuron.nmodl`,
including `NmodlDriver` (parser) and the Sympy-based visitors that
solve DERIVATIVE-cnexp and KINETIC blocks symbolically. This module
fixes one pathing quirk and exposes a small typed view of the parsed
AST suitable for the M6 codegen.

NMODLHOME quirk
---------------
``neuron.nmodl/__init__.py`` defaults ``NMODLHOME`` to
``<NRN_PREFIX>/share/nrn``, but the Sympy visitors look for
``<NMODLHOME>/lib/libpywrapper.dylib``, which actually lives at
``<NRN_PREFIX>/lib/libpywrapper.dylib``. We override ``NMODLHOME`` to
``<NRN_PREFIX>`` (i.e. the ``.data`` directory) before importing
``neuron.nmodl``. Without this, ``SympySolverVisitor`` raises
``RuntimeError: NMODLHOME doesn't have lib/libpywrapper library``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path

# Set NMODLHOME *before* importing neuron.nmodl. Idempotent: if a user
# has already exported NMODLHOME themselves, respect that.
_nrn_origin = find_spec("neuron")
if _nrn_origin is None:  # pragma: no cover - fem_neuron requires neuron
    raise ImportError(
        "fem_neuron._codegen requires NEURON installed in the same "
        "environment (provides `neuron.nmodl`)."
    )
_NRN_PREFIX = str(Path(_nrn_origin.origin).parent / ".data")
os.environ.setdefault("NMODLHOME", _NRN_PREFIX)

from neuron import nmodl as _nmodl  # noqa: E402
from neuron.nmodl import dsl as _dsl  # noqa: E402
from neuron.nmodl import ast as _ast  # noqa: E402
from neuron.nmodl import visitor as _visitor  # noqa: E402


# -----------------------------------------------------------------------------
# Public API.
# -----------------------------------------------------------------------------


@dataclass
class ModSummary:
    """Lightweight readable view of a parsed `.mod` file.

    Built from the post-Sympy-visitors AST, so DERIVATIVE blocks are
    already solvable and BREAKPOINT has had `CONDUCTANCE` statements
    injected by `SympyConductanceVisitor`. Designed for human review and
    quick test-time assertions; the codegen itself walks the AST
    directly.
    """

    suffix: str | None
    states: list[str] = field(default_factory=list)
    parameters: list[str] = field(default_factory=list)
    assigned: list[str] = field(default_factory=list)
    ranges: list[str] = field(default_factory=list)
    # Ions: each entry is (name, read, write).
    ions: list[tuple[str, list[str], list[str]]] = field(default_factory=list)
    nonspecific_currents: list[str] = field(default_factory=list)
    has_initial: bool = False
    has_breakpoint: bool = False
    has_derivative: bool = False
    has_kinetic: bool = False
    has_verbatim: bool = False
    procedures: list[str] = field(default_factory=list)
    functions: list[str] = field(default_factory=list)


def parse_mod(source: str | os.PathLike, *, run_sympy: bool = True):
    """Parse a `.mod` file (path or raw source string) and return the AST.

    If ``run_sympy`` is True (default), `SympyConductanceVisitor` then
    `SympySolverVisitor` are applied so DERIVATIVE-cnexp becomes
    closed-form and BREAKPOINT gets `CONDUCTANCE g_<chan> USEION <ion>`
    annotations injected. Order matters — conductance must run first
    because the solver expects the annotated BREAKPOINT.

    Parameters
    ----------
    source : str | path-like
        Either NMODL source text, or a filesystem path to a `.mod` file.
        Heuristic: paths ending in `.mod` (or any `Path` instance) are
        read; everything else is treated as source.
    run_sympy : bool
        Whether to run the Sympy visitors. Set False for AST-shape tests
        that don't want the rewrites.

    Returns
    -------
    nmodl.ast.Program
        The (possibly rewritten) AST root.

    Raises
    ------
    NotImplementedError
        If a `VERBATIM` block is found. Codegen cannot translate raw C
        to Python; the user must hand-port that one mechanism.
    """
    if isinstance(source, Path) or (
        isinstance(source, str) and source.endswith(".mod") and os.path.exists(source)
    ):
        src = Path(source).read_text()
        origin = str(source)
    else:
        src = str(source)
        origin = "<string>"

    driver = _dsl.NmodlDriver()
    ast_root = driver.parse_string(src)

    _check_no_verbatim(ast_root, origin=origin)

    if run_sympy:
        _visitor.SympyConductanceVisitor().visit_program(ast_root)
        _visitor.SympySolverVisitor().visit_program(ast_root)
        # KineticBlockVisitor rewrites KINETIC blocks into ODE systems.
        # Safe no-op if there's no KINETIC block.
        _visitor.KineticBlockVisitor().visit_program(ast_root)

    return ast_root


def summarize_mod(source: str | os.PathLike, *, run_sympy: bool = True) -> ModSummary:
    """Return a `ModSummary` for the given `.mod` source or path.

    Convenience for tests and the M6 codegen front-end. The summary is
    extracted from the post-Sympy AST so it reflects what the codegen
    will actually see.
    """
    ast_root = parse_mod(source, run_sympy=run_sympy)
    return _build_summary(ast_root)


# -----------------------------------------------------------------------------
# AST utilities.
# -----------------------------------------------------------------------------


def _check_no_verbatim(ast_root, *, origin: str) -> None:
    """Raise NotImplementedError if the AST contains any VERBATIM blocks.

    See ``project_m6_verbatim_limitation.md``: VERBATIM is opaque raw C,
    we cannot synthesize a Python equivalent without a C parser.
    """
    lookup = _visitor.AstLookupVisitor()
    nodes = lookup.lookup(ast_root, _ast.AstNodeType.VERBATIM)
    if nodes:
        # Try to give a useful pointer; node text in the AST round-trips.
        snippet = _nmodl.to_nmodl(nodes[0]).strip().splitlines()[0:2]
        raise NotImplementedError(
            f"{origin}: VERBATIM block found in NMODL source — "
            f"fem_neuron's codegen cannot translate raw C to Python.\n"
            f"  First line(s): {' / '.join(snippet)}\n"
            f"Hand-port this mechanism to a Python IonicModel subclass, "
            f"or use a version of the channel that doesn't use VERBATIM."
        )


def _node_name(node) -> str | None:
    """Best-effort name extraction from heterogeneous AST node shapes."""
    if hasattr(node, "name"):
        n = node.name
        if hasattr(n, "value") and hasattr(n.value, "value"):
            return n.value.value
        if hasattr(n, "value"):
            return str(n.value)
        return str(n)
    return None


def _build_summary(ast_root) -> ModSummary:
    """Walk the AST and populate a ModSummary."""
    lookup = _visitor.AstLookupVisitor()
    s = ModSummary(suffix=None)

    # NEURON block: SUFFIX, USEION, NONSPECIFIC_CURRENT, RANGE.
    for nblk in lookup.lookup(ast_root, _ast.AstNodeType.NEURON_BLOCK):
        for stmt in nblk.statement_block.statements:
            ntype = stmt.get_node_type_name()
            if ntype == "Suffix":
                s.suffix = _nmodl.to_nmodl(stmt.name).strip()
            elif ntype == "Useion":
                ion_name = stmt.name.value.value
                read = [v.name.value.value for v in (stmt.readlist or [])]
                write = [v.name.value.value for v in (stmt.writelist or [])]
                s.ions.append((ion_name, read, write))
            elif ntype == "Nonspecific":
                for v in (stmt.currents or []):
                    s.nonspecific_currents.append(v.name.value.value)
            elif ntype == "Range":
                for v in (stmt.variables or []):
                    s.ranges.append(v.name.value.value)

    # STATE / PARAMETER / ASSIGNED.
    for blk in lookup.lookup(ast_root, _ast.AstNodeType.STATE_BLOCK):
        for d in blk.definitions:
            name = _node_name(d)
            if name:
                s.states.append(name)
    for blk in lookup.lookup(ast_root, _ast.AstNodeType.PARAM_BLOCK):
        for d in blk.statements:
            name = _node_name(d)
            if name:
                s.parameters.append(name)
    for blk in lookup.lookup(ast_root, _ast.AstNodeType.ASSIGNED_BLOCK):
        for d in blk.definitions:
            name = _node_name(d)
            if name:
                s.assigned.append(name)

    # Block presence flags.
    s.has_initial = bool(lookup.lookup(ast_root, _ast.AstNodeType.INITIAL_BLOCK))
    s.has_breakpoint = bool(lookup.lookup(ast_root, _ast.AstNodeType.BREAKPOINT_BLOCK))
    s.has_derivative = bool(lookup.lookup(ast_root, _ast.AstNodeType.DERIVATIVE_BLOCK))
    s.has_kinetic = bool(lookup.lookup(ast_root, _ast.AstNodeType.KINETIC_BLOCK))
    s.has_verbatim = bool(lookup.lookup(ast_root, _ast.AstNodeType.VERBATIM))

    for blk in lookup.lookup(ast_root, _ast.AstNodeType.PROCEDURE_BLOCK):
        n = _node_name(blk)
        if n:
            s.procedures.append(n)
    for blk in lookup.lookup(ast_root, _ast.AstNodeType.FUNCTION_BLOCK):
        n = _node_name(blk)
        if n:
            s.functions.append(n)

    return s
