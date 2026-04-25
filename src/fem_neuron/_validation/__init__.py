"""Validation utilities — analytic cable solutions and a NEURON reference runner.

Used to verify the FEM backend against (1) closed-form solutions of the cable
equation in regimes where they exist, and (2) NEURON itself.

These live inside the package (rather than in `tests/`) so they can be reused
from notebooks and benchmark scripts, but are private (`_validation`) — not
part of the public API.
"""

from fem_neuron._validation.cable_analytic import (
    space_constant_um,
    input_resistance_megohm,
    sealed_cylinder_steady_state_voltage_mV,
    tau_m_ms,
)

__all__ = [
    "space_constant_um",
    "input_resistance_megohm",
    "sealed_cylinder_steady_state_voltage_mV",
    "tau_m_ms",
]
