"""Neumann-BC-style IClamp at membrane facets.

The bulk-source approach in ``apply_intracellular_current_injection``
(2026-04-25) sets ``problem.f_phi_i`` to a volumetric mol/(m³·s) field
in a small ICS region near the IClamp's 3D position. That works on
small cells but undercounts V_m by ~10-20× at all scales, and at
~30 sections+ the signal falls below KSP rtol = 1e-8 entirely
(see ``m5_diagnostic_passive.py``).

This module implements the alternative: place the current as a
**Neumann condition on the membrane** of a chosen gamma_tag, integrated
with ``dS(gamma_tag)`` exactly like channel currents enter the form.
Maps directly to NEURON's "current at a 1D node" semantics.

Why it should work where the bulk source fails:

* The IClamp current is in the same form as channel currents (`I_ch`)
  in cgx's variational form — same units, same integration domain,
  same dofs touched. Conditioning of the resulting linear system is
  no worse than the channel-only case.
* No bulk-volume averaging — the source magnitude isn't divided by an
  ICS volume that grows with cell size.
* No mass injection (consistent with NEURON's IClamp, which carries no
  specific ion). Side effect: charge balance with the per-ion
  concentrations isn't strictly maintained, but cgx's KNP-EMI tracks
  potential and concentrations separately so this is a small drift,
  not a divergence.

Caller is responsible for:
  - Knowing which gamma_tag the IClamp targets (legacy single-mech
    path uses tag=4, per-section path uses TAG_MEMBRANE_BASE+i).
  - Computing or supplying the section's membrane area in m².
"""

from __future__ import annotations

import dolfinx
import numpy as np
import ufl
from mpi4py import MPI


def membrane_area_for_tag(problem, gamma_tag: int, weight=1.0) -> float:
    """Compute total membrane area (m²) of the facets matching `gamma_tag`.

    Integrates ``1.0 * dS(gamma_tag)`` across all ranks. Used to convert
    a target IClamp current (A) into a uniform current density (A/m²)
    over the chosen gamma_tag's facets.
    """
    # A `weight` restricted to one side needs cgx's own measure, whose "+"
    # is always the intracellular side.
    dS = (ufl.Measure("dS", domain=problem.mesh, subdomain_data=problem.boundaries)
          if isinstance(weight, float) else problem.dS)
    one_form = dolfinx.fem.form(weight * dS(int(gamma_tag)))
    local_area = float(dolfinx.fem.assemble_scalar(one_form))
    return float(problem.mesh.comm.allreduce(local_area, op=MPI.SUM))


def apply_iclamp_at_membrane(
    problem,
    *,
    gamma_tag: int,
    I_inj_nA: float,
    area_m2: float | None = None,
    delay_ms: float = 0.0,
    dur_ms: float = float("inf"),
) -> dict:
    """Wire a Neumann-BC IClamp into ``problem`` at facets of `gamma_tag`.

    Parameters
    ----------
    problem
        cgx ``ProblemKNPEMI`` instance; the variational form must NOT yet
        be set up — call this BEFORE ``problem.setup_variational_form()``.
    gamma_tag : int
        Membrane facet tag where the IClamp applies.
    I_inj_nA : float
        Total injected current in nA, NEURON's sign convention (positive
        amp = inward, depolarizing).
    area_m2 : float, optional
        Total membrane area of the gamma_tag in m². If None, computed
        automatically.
    delay_ms : float
        Time at which the IClamp turns on (ms). Default 0 = on from t=0.
    dur_ms : float
        Duration the IClamp stays on (ms). Default infinity = on forever.

    The IClamp's gamma_tag Constant is updated each FEM step by
    ``_apply_iclamp_schedules`` (called from the solver loop) so the
    on/off transition at delay_ms / delay_ms+dur_ms is honored.

    Returns
    -------
    dict
        Diagnostic info.
    """
    if area_m2 is None:
        area_m2 = membrane_area_for_tag(problem, gamma_tag)
    if area_m2 <= 0:
        raise ValueError(
            f"Cannot apply Neumann IClamp on gamma_tag={gamma_tag}: area={area_m2}. "
            f"Check that the tag is registered and has membrane facets."
        )
    I_density_peak = (I_inj_nA * 1e-9) / area_m2  # A/m²
    # Merge into any existing IClamp dict (allows multiple IClamps).
    current = {
        int(t): float(c.value) for t, c in problem.iclamp_neumann_by_tag.items()
    }
    # Register at peak so set_iclamp_neumann_by_tag creates the Constant.
    # The actual value gets toggled by the solver-loop schedule update.
    current[int(gamma_tag)] = float(I_density_peak)
    problem.set_iclamp_neumann_by_tag(current)
    # Initial value: 0 if delay > 0 else peak.
    constant = problem.iclamp_neumann_by_tag[int(gamma_tag)]
    if delay_ms > 0:
        constant.value = 0.0
    # Register schedule for solver loop.
    if not hasattr(problem, "_iclamp_schedules"):
        problem._iclamp_schedules = []
    problem._iclamp_schedules.append({
        "constant": constant,
        "peak_value": float(I_density_peak),
        "delay_s": float(delay_ms) * 1e-3,
        "end_s": float(delay_ms + dur_ms) * 1e-3,
        "gamma_tag": int(gamma_tag),
    })
    return {
        "gamma_tag": int(gamma_tag),
        "area_m2": float(area_m2),
        "I_density_A_per_m2": float(I_density_peak),
        "I_inj_nA": float(I_inj_nA),
        "delay_ms": float(delay_ms),
        "dur_ms": float(dur_ms),
    }


def apply_iclamp_schedules(problem, t_s: float) -> None:
    """Update IClamp Constant values based on simulation time.

    Called by the FEM solver loop before each step. For each registered
    IClamp schedule, sets ``constant.value`` to ``peak_value`` if t is
    in [delay_s, end_s), else 0.
    """
    for sched in getattr(problem, "_iclamp_schedules", []):
        if sched["delay_s"] <= t_s < sched["end_s"]:
            sched["constant"].value = sched["peak_value"]
        else:
            sched["constant"].value = 0.0
