"""Membrane mechanisms (ion channels, pumps, etc.) for fem_neuron.

These are the FEM-side analog of NEURON's NMODL `MECHANISM` blocks. Each
mechanism is a subclass of cgx's `IonicModel` ABC; its `_eval()` method
returns the per-membrane channel current density [A/m²] as a UFL
expression in `problem.phi_M` (and per-ion concentrations under
KNP-EMI). Mechanisms are attached to specific membrane tags via the
`tags=` constructor argument.

Currently: only `PassiveLeak` (M1). HH and more channel types ride in
at M3+. Eventually (M6) we generate these from NMODL ASTs.

Note: cgx ships separate `IonicModel` ABCs in its EMI and KNP-EMI
modules. M1–M2 use EMI; M3+ use KNP-EMI (for ion-specific reversal
potentials). The same `PassiveLeak` semantics apply in both — we
provide both subclasses below.
"""

from fem_neuron.mechanisms.passive import PassiveLeak

__all__ = ["PassiveLeak"]
