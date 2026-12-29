"""M&S j7 diagnostic: 1 nA step at the soma from t=1 ms, 5 ms total.

Fires one AP within ~1.5 ms of stim onset, so it's ~8× cheaper than the
fig1b protocol in ``comparisons/ms_j7/`` while exercising the same cell,
mesh and channels. Records Na/Kv gates and [Ca]_i on both backends for
``diag_compare.py``.

``FEM_LHS_STRIDE=N`` / ``FEM_LHS_DV_MV=x`` in the environment set
``solver.reassemble_lhs_every`` (default 1) / ``reassemble_lhs_dv_mV``
(default 0). ``FEM_DT_MS`` sets the time step and ``FEM_GRADE_UM`` the ECS
mesh grading. Use the runner's ``--tag`` to keep such runs side by side.

Run via ``python comparisons/runner.py ms_j7_diag``.
"""
from __future__ import annotations

import copy
import importlib.util
import os
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "_ms_j7_scenario", Path(__file__).parent.parent / "ms_j7" / "scenario.py"
)
_ms_j7 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ms_j7)

WORKING_DIR = _ms_j7.WORKING_DIR

_fem_config = copy.deepcopy(_ms_j7.FEM_CONFIG)
_fem_config["solver"]["reassemble_lhs_every"] = int(os.environ.get("FEM_LHS_STRIDE", "1"))
_fem_config["solver"]["reassemble_lhs_dv_mV"] = float(os.environ.get("FEM_LHS_DV_MV", "0"))

# Elements grow half as fast from the membrane as in ms_j7: twice the mesh
# points, for V_e within a few percent.
_fem_config["mesh"]["grade_distance_um"] = float(os.environ.get("FEM_GRADE_UM", "2400"))

META = {
    "title": "M&S 1996 j7 — 1 nA step at soma (diagnostic)",
    "site": "iseg(0.5)",
    "stim_t_ms": 1.0,
    "stim_amp_nA": 1.0,
    "stim_dur_ms": 900.0,
    "v_e_t_radii_um": (70.0, 100.0),
    "fem_config": _fem_config,
}


def run(h) -> dict:
    tstop = float(os.environ.get("FEM_TSTOP_MS", "5.0"))
    return _ms_j7.run_protocol(h, amp_nA=1.0, delay_ms=1.0, tstop_ms=tstop,
                               dt_ms=float(os.environ.get("FEM_DT_MS", "0.025")))
