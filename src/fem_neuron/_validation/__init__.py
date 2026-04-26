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
from fem_neuron._validation.cylinder_compare import (
    CylinderScenario,
    SimResult,
    analytic_iclamp_steady_state_mV,
    analytic_uniform_rc_decay,
    run_fem,
    run_neuron,
)
from fem_neuron._validation.plotting import plot_spatial, plot_temporal
from fem_neuron._validation.line_source import (
    SegmentImemRecording,
    cgx_sigma_e_S_per_m,
    fem_passive_imem_from_vm,
    finalize_neuron_recording,
    line_source_potential,
    record_neuron_segment_imem,
)

__all__ = [
    "space_constant_um",
    "input_resistance_megohm",
    "sealed_cylinder_steady_state_voltage_mV",
    "tau_m_ms",
    "CylinderScenario",
    "SimResult",
    "analytic_iclamp_steady_state_mV",
    "analytic_uniform_rc_decay",
    "run_fem",
    "run_neuron",
    "plot_spatial",
    "plot_temporal",
    "SegmentImemRecording",
    "line_source_potential",
    "record_neuron_segment_imem",
    "finalize_neuron_recording",
    "fem_passive_imem_from_vm",
]
