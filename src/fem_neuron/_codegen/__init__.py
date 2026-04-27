"""NMODL → cgx IonicModel code generator.

M6 of the project plan. Parses NMODL `.mod` files via the BBP nmodl AST
that ships with NEURON 9.0.1 (`neuron.nmodl`), runs the Sympy-based
visitors that turn DERIVATIVE-cnexp into closed-form Rush-Larsen and
KINETIC into ODE systems, then walks the cleaned-up AST to emit a
`CGx.KNPEMI.KNPEMIx_ionic_model.IonicModel` subclass.

The package is laid out in slices so each stage is independently
testable:

- ``nmodl_loader`` — wraps ``neuron.nmodl`` with the NMODLHOME path
  fix and exposes ``parse_mod(path_or_src)`` returning the AST.
- (next) AST → semantic dataclasses (states, ions, currents, rate
  expressions).
- (next) emit ``IonicModel`` subclass: ``_init``, ``_eval(ion_idx)``,
  ``update_gating_variables``.

VERBATIM blocks raise ``NotImplementedError`` per
``project_m6_verbatim_limitation.md``.
"""

from __future__ import annotations

from .nmodl_loader import parse_mod, summarize_mod, ModSummary
from .mech_spec import MechSpec, extract_spec
from .emit import emit_python, write_python

__all__ = [
    "parse_mod",
    "summarize_mod",
    "ModSummary",
    "MechSpec",
    "extract_spec",
    "emit_python",
    "write_python",
]
