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
modules. We use **KNP-EMI throughout** (cgx's EMI module has unfixed
upstream bugs — see PROJECT_PLAN log entries for 2026-04-25). For a
"passive cable" use case in KNP-EMI we route all leak current through
one ion (default Cl) so the membrane current density is exactly
`g_leak * (phi_m - e_leak)` on each facet, decoupled from Nernst
potentials of other ions.
"""

from fem_neuron.mechanisms.current_injection import apply_intracellular_current_injection
from fem_neuron.mechanisms.passive import PassiveLeak

__all__ = ["PassiveLeak", "apply_intracellular_current_injection"]
