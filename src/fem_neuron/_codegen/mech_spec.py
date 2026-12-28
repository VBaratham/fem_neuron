"""Typed view of a parsed NMODL mechanism — drives code emission.

`MechSpec` holds enough metadata to emit a `CGx.KNPEMI...IonicModel`
subclass: the mechanism's NEURON-block declarations (suffix, ions,
nonspecific currents), STATE/PARAMETER blocks, and references to the
post-Sympy AST sub-blocks for INITIAL / DERIVATIVE / BREAKPOINT and any
PROCEDURE / FUNCTION blocks. The AST is kept opaque (typing.Any) — the
translator (`fem_neuron._codegen.translator`) walks it directly to emit
Python statement bodies.

Built from the post-Sympy AST so DERIVATIVE-cnexp updates and
SympyConductance-injected hints are already in the BREAKPOINT — see
`nmodl_loader.parse_mod`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from neuron import nmodl as _nmodl
from neuron.nmodl import ast as _ast
from neuron.nmodl import visitor as _visitor


# -----------------------------------------------------------------------------
# Dataclasses.
# -----------------------------------------------------------------------------


@dataclass
class Parameter:
    """One NMODL `PARAMETER` entry: `name = default (units) <range>`."""

    name: str
    default: float | None
    units: str | None


@dataclass
class IonRef:
    """One NMODL `USEION ion READ ... WRITE ...` declaration."""

    name: str          # e.g. "na"
    read: list[str]    # e.g. ["ena"]
    write: list[str]   # e.g. ["ina"]


@dataclass
class Procedure:
    """An NMODL PROCEDURE — has side effects, no return."""

    name: str
    args: list[str]
    body_ast: Any   # StatementBlock AST node


@dataclass
class Function:
    """An NMODL FUNCTION — assigns to its own name (NMODL convention)."""

    name: str
    args: list[str]
    body_ast: Any


@dataclass
class MechSpec:
    """Everything the emitter needs to produce one IonicModel subclass."""

    suffix: str
    states: list[str] = field(default_factory=list)
    parameters: list[Parameter] = field(default_factory=list)
    assigned: list[str] = field(default_factory=list)
    ions: list[IonRef] = field(default_factory=list)
    nonspecific_currents: list[str] = field(default_factory=list)

    # Statement-block AST nodes. None if the source mech doesn't have it.
    initial_body_ast: Any = None
    derivative_body_ast: Any = None
    breakpoint_body_ast: Any = None

    procedures: list[Procedure] = field(default_factory=list)
    functions: list[Function] = field(default_factory=list)


# -----------------------------------------------------------------------------
# Extraction.
# -----------------------------------------------------------------------------


def extract_spec(ast_root) -> MechSpec:
    """Walk a (post-Sympy) AST and produce a `MechSpec`.

    Caller is responsible for first running `parse_mod` (which applies
    SympyConductance + SympySolverVisitor + KineticBlockVisitor and
    rejects VERBATIM blocks).
    """
    look = _visitor.AstLookupVisitor()

    suffix = _extract_suffix(ast_root, look)
    spec = MechSpec(suffix=suffix)

    # NEURON block: ions, nonspecific currents.
    for nblk in look.lookup(ast_root, _ast.AstNodeType.NEURON_BLOCK):
        for stmt in nblk.statement_block.statements:
            ntype = stmt.get_node_type_name()
            if ntype == "Useion":
                spec.ions.append(
                    IonRef(
                        name=stmt.name.value.value,
                        read=[v.name.value.value for v in (stmt.readlist or [])],
                        write=[v.name.value.value for v in (stmt.writelist or [])],
                    )
                )
            elif ntype == "Nonspecific":
                for v in (stmt.currents or []):
                    spec.nonspecific_currents.append(v.name.value.value)

    # STATE.
    for blk in look.lookup(ast_root, _ast.AstNodeType.STATE_BLOCK):
        for d in blk.definitions:
            n = _node_name(d)
            if n:
                spec.states.append(n)

    # PARAMETER (PARAM_BLOCK in this AST flavor). Older mods (M&S, Hay,
    # BBP) declare `v`, `celsius`, `ek`, `cai`, … here without a value
    # just to give them units; those are system / ion-shared variables,
    # not parameters.
    ion_shared = {"v", "t", "dt", "celsius"}
    for ion in spec.ions:
        n = ion.name
        ion_shared.update(ion.read, ion.write, {f"i{n}", f"e{n}", f"{n}i", f"{n}o"})
    for blk in look.lookup(ast_root, _ast.AstNodeType.PARAM_BLOCK):
        for d in blk.statements:
            kind = d.get_node_type_name()
            if kind == "ParamAssign":
                param = _parameter_from_ast(d)
                if param.default is None and param.name in ion_shared:
                    continue
                spec.parameters.append(param)

    # ASSIGNED — variables read/written but not parameters or states.
    for blk in look.lookup(ast_root, _ast.AstNodeType.ASSIGNED_BLOCK):
        for d in blk.definitions:
            n = _node_name(d)
            if n:
                spec.assigned.append(n)

    # INITIAL / DERIVATIVE / BREAKPOINT blocks.
    init_blocks = look.lookup(ast_root, _ast.AstNodeType.INITIAL_BLOCK)
    if init_blocks:
        spec.initial_body_ast = init_blocks[0].statement_block
    deriv_blocks = look.lookup(ast_root, _ast.AstNodeType.DERIVATIVE_BLOCK)
    if deriv_blocks:
        spec.derivative_body_ast = deriv_blocks[0].statement_block
    bp_blocks = look.lookup(ast_root, _ast.AstNodeType.BREAKPOINT_BLOCK)
    if bp_blocks:
        spec.breakpoint_body_ast = bp_blocks[0].statement_block

    # PROCEDURE / FUNCTION definitions.
    for blk in look.lookup(ast_root, _ast.AstNodeType.PROCEDURE_BLOCK):
        spec.procedures.append(
            Procedure(
                name=_node_name(blk),
                args=[a.name.value.value for a in (blk.parameters or [])],
                body_ast=blk.statement_block,
            )
        )
    for blk in look.lookup(ast_root, _ast.AstNodeType.FUNCTION_BLOCK):
        spec.functions.append(
            Function(
                name=_node_name(blk),
                args=[a.name.value.value for a in (blk.parameters or [])],
                body_ast=blk.statement_block,
            )
        )

    return spec


# -----------------------------------------------------------------------------
# Helpers.
# -----------------------------------------------------------------------------


def _node_name(node) -> str | None:
    """Best-effort name extraction from heterogeneous AST shapes."""
    if hasattr(node, "name"):
        n = node.name
        if hasattr(n, "value") and hasattr(n.value, "value"):
            return n.value.value
        if hasattr(n, "value"):
            return str(n.value)
        return str(n)
    return None


def _extract_suffix(ast_root, look) -> str:
    for nblk in look.lookup(ast_root, _ast.AstNodeType.NEURON_BLOCK):
        for stmt in nblk.statement_block.statements:
            if stmt.get_node_type_name() == "Suffix":
                # Suffix has form "SUFFIX <name>" — first child is the
                # keyword, second is the suffix name. Walk for the
                # actual mech name, which is everything after "SUFFIX ".
                txt = _nmodl.to_nmodl(stmt).strip()
                parts = txt.split(maxsplit=1)
                if len(parts) == 2:
                    return parts[1].strip()
    return "anon"


def _parameter_from_ast(node) -> Parameter:
    """Translate one ParamAssign AST node to our `Parameter`."""
    name = _node_name(node)
    default = None
    units = None
    if getattr(node, "value", None) is not None:
        try:
            default = float(_nmodl.to_nmodl(node.value).strip())
        except (ValueError, AttributeError):
            default = None
    if getattr(node, "unit", None) is not None:
        u_txt = _nmodl.to_nmodl(node.unit).strip()
        units = u_txt.strip("()")
    return Parameter(name=name, default=default, units=units)
