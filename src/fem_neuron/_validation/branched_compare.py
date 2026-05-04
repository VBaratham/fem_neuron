"""Backward-compatibility shim — superseded by ``cell_compare``.

The branched FEM driver was the only path actually used by the shim
(``_continuerun_cell`` in _h.py routes both single- and multi-section
scenarios through it), so the "branched" qualifier was misleading.
The module + classes were renamed to ``cell_compare`` / ``CellScenario``
/ ``CellSimResult`` / ``run_fem_cell``.

This file re-exports the new names under their old names so external
scripts in ``experiments/`` continue to import without changes. New
code should import from ``cell_compare`` directly.
"""
from fem_neuron._validation.cell_compare import (  # noqa: F401
    CellScenario as BranchedScenario,
    CellSimResult as BranchedSimResult,
    run_fem_cell as run_fem_branched,
    _locate_membrane_dofs_at_3d_points,
)
