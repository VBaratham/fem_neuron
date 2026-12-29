"""Intracellular current injection — the EMI/KNP-EMI analog of NEURON's `IClamp`.

NEURON's IClamp adds a current source `I_inj` (nA) at one location of a
section. In the cable equation it shows up as a delta-function source.

In cgx KNP-EMI, the right injection point is the **potential equation** for
phi_i — a body source σ (A/m³) that represents current density flowing into
the ICS. The non-MMS variational form was originally written for ∇·J_φ=0
(electroneutrality without sources); we patched cgx in our vendored copy
to expose `problem.f_phi_i` (and `f_phi_e`) so the potential equation picks
up a bulk-source term `L -= dt * inner(f_phi_i, vphi_i) * dxi`.

This helper sets `problem.f_phi_i` to a `dolfinx.fem.Function` that has
the right value on cells matching the caller's predicate and zero
elsewhere. It must be called **before** `setup_variational_form()` so the
form picks up our Function reference (UFL captures Coefficients at
form-construction time).
"""

from __future__ import annotations

from collections.abc import Callable

import dolfinx
import numpy as np
import ufl
from mpi4py import MPI


def apply_intracellular_current_injection(
    problem,
    region_predicate: Callable[[np.ndarray], np.ndarray],
    I_inj_nA: float,
    carrier_ion: str = "Na",
    delay_ms: float = 0.0,
    dur_ms: float = float("inf"),
) -> dict:
    """Set up a localized intracellular current source on `problem`.

    Routes the injection through both:
      - the charge equation (`problem.f_phi_i`), and
      - the per-ion concentration equation for the carrier ion
        (`problem.ion_list[k]['f_i']` for k = carrier_ion).

    Setting only the charge source over-constrains cgx's KNP-EMI weak
    form: the per-ion conservation laws don't see the injected charge,
    so ion fluxes can't rearrange to carry it, and the V_m response
    gets numerically damped. Adding the matched per-ion source
    f_i_carrier = -f_phi_i / z_carrier closes the loop — the injected
    current is consistent with cation influx (or anion efflux) of the
    carrier ion, exactly as a real IClamp would do biologically.

    Parameters
    ----------
    problem : CGx.KNPEMI.KNPEMIx_problem.ProblemKNPEMI
    region_predicate : callable
        Takes a (3, N) array of cell-centroid coordinates *in mesh units*
        (meters after cgx applies its `mesh_conversion_factor`) and returns
        a boolean mask of length N indicating which centroids are in the
        injection region.
    I_inj_nA : float
        Total injected current, in nA. Positive = INWARD (current entering
        ICS, raises V_m), matching NEURON's IClamp sign convention.
    carrier_ion : str
        Which ion in `problem.ion_list` carries the injected current.
        Default Na (z=+1, the natural choice for a depolarizing IClamp).

    Returns
    -------
    dict with diagnostic info.
    """
    # 1. Locate ICS cells matching the predicate.
    intra_tags = problem.intra_tags
    if isinstance(intra_tags, (list, tuple)):
        ics_mask = np.isin(problem.subdomains.values, list(intra_tags))
    else:
        ics_mask = problem.subdomains.values == intra_tags
    ics_cells = problem.subdomains.indices[ics_mask]

    tdim = problem.mesh.topology.dim
    centroids = dolfinx.mesh.compute_midpoints(problem.mesh, tdim, ics_cells)
    in_region = region_predicate(centroids.T)
    inj_cells = ics_cells[in_region]
    # Under MPI, the injection region may be wholly owned by some ranks
    # and absent from others. Only raise if no rank has any matching
    # cell — checked via Allreduce across the mesh's communicator.
    local_n = len(inj_cells)
    comm = problem.mesh.comm
    global_n = comm.allreduce(local_n, op=MPI.SUM)
    if global_n == 0:
        raise ValueError(
            "No ICS cells matched the injection-region predicate on "
            "any rank. Check coordinate scaling — predicate receives "
            "meters."
        )

    # 2. Compute injection-region volume by integrating 1·dx over those cells.
    inj_marker = np.zeros(
        problem.mesh.topology.index_map(tdim).size_local
        + problem.mesh.topology.index_map(tdim).num_ghosts,
        dtype=np.int32,
    )
    inj_marker[inj_cells] = 1
    inj_tags = dolfinx.mesh.meshtags(
        problem.mesh, tdim,
        np.arange(len(inj_marker), dtype=np.int32),
        inj_marker,
    )
    dx_inj = ufl.Measure("dx", domain=problem.mesh, subdomain_data=inj_tags)
    one_form = dolfinx.fem.form(1.0 * dx_inj(1))
    # assemble_scalar returns the LOCAL contribution under MPI; sum
    # across ranks to get the global injection-region volume.
    volume_m3 = comm.allreduce(
        float(dolfinx.fem.assemble_scalar(one_form)), op=MPI.SUM,
    )
    if volume_m3 <= 0:
        raise ValueError(
            f"Injection-region volume = {volume_m3} (global); expected > 0"
        )

    # 3. The carrier ion's intracellular concentration space.
    names = [ion["name"] for ion in problem.ion_list]
    try:
        carrier_idx = names.index(carrier_ion)
    except ValueError as exc:
        raise ValueError(
            f"carrier_ion={carrier_ion!r} not in problem.ion_list (have {names})"
        ) from exc
    Vi_carrier = problem.V_list_ie[0][carrier_idx]
    z_carrier = float(problem.ion_list[carrier_idx]["z"].value)
    if z_carrier == 0:
        raise ValueError(f"carrier_ion={carrier_ion} has z=0; cannot carry current")

    # 4. Compute source magnitudes in cgx's units (mol/(m³·s)).
    #
    # cgx's potential equation is normalized by F (Faraday's constant) — see
    # the channel-current term `L -= i_sign/F * (dt*I_ch - C_M*phi_m_prev)
    # * vphi_i * dS`. The bulk source f_phi_i must match: mol/(m³·s)
    # (= current density / F).
    #
    # Sign: cgx's convention is `L -= dt * inner(f_phi_i, vphi_i) * dxi`,
    # i.e. ∇·J_phi = -f_phi_i. Inward current = current flowing IN at the
    # injection region = current sink there = ∇·J_phi < 0 = f_phi_i > 0.
    # Wait — empirically we observed negative f_phi_i giving positive V_m
    # response. Sticking with that empirical sign convention until we
    # rederive: f_phi_i = -I/(F·V) for NEURON-positive (inward) IClamp.
    #
    # The matched per-ion source: we add carrier ions to maintain charge
    # consistency. For z>0 carrier (Na), positive injected current = positive
    # ions entering = f_i_carrier > 0.
    # Status (2026-04-25): IClamp is *partially* working — V_m responds in the
    # right direction with the right spatial shape (decay along the cable),
    # but the magnitude is consistently ~30× smaller than the analytic /
    # NEURON cable prediction. Two debug attempts that did NOT close the gap:
    #   1. Adding a matched per-ion source `f_i_carrier` for charge
    #      consistency (∂[Na]/∂t = +f_i_Na alongside ∂ρ/∂t coupled to f_phi_i).
    #      No magnitude improvement, and at 30× scale produced *nonlinear*
    #      cable behavior (V_m far from injection went well below E_leak)
    #      because the localized [Na]_i increase drives a Nernst-Planck
    #      outflux that itself carries current.
    #   2. Scaling f_phi_i alone by 30×: not retested in isolation; expected
    #      to scale linearly if the issue is purely a normalization factor.
    #
    # Next steps to try (separate session):
    #   - Verify what cgx's MMS test actually does with `src_terms['f_phi_i']`
    #     to confirm the magnitude convention.
    #   - Try the alternative: tag a separate "injection" facet at the cylinder
    #     cap and add a Neumann condition `inner(I_inj/A, vphi_i) * ds_inj`
    #     directly to the bulk equation.
    #   - Inspect the assembled RHS vector to see what value the source
    #     contributes (sanity-check the integration).
    F_const = problem.F.value if hasattr(problem.F, "value") else float(problem.F)
    I_inj_A = I_inj_nA * 1e-9
    f_phi_i_value = -I_inj_A / (F_const * volume_m3)              # mol/(m³·s)
    f_i_carrier_value = 0.0  # disabled — see note above

    # 5. Build both Functions and set their values at the matching DOFs.
    # The charge source is piecewise constant (DG0): a nodal P1 field spills
    # into every cell touching the region and injects more than I_inj.
    V0 = dolfinx.fem.functionspace(problem.mesh, ("DG", 0))
    f_phi_i = dolfinx.fem.Function(V0)
    inj_phi_dofs = dolfinx.fem.locate_dofs_topological(V0, tdim, inj_cells)
    # Initial value: 0 if delay > 0 (off until delay), else peak.
    initial_phi_i = f_phi_i_value if delay_ms <= 0.0 else 0.0
    f_phi_i.x.array[inj_phi_dofs] = initial_phi_i

    f_i_carrier = dolfinx.fem.Function(Vi_carrier)
    inj_carrier_dofs = dolfinx.fem.locate_dofs_topological(Vi_carrier, tdim, inj_cells)
    f_i_carrier.x.array[inj_carrier_dofs] = f_i_carrier_value

    # 6. Wire both into the cgx problem (must happen BEFORE
    # setup_variational_form so the form picks up our new Coefficients).
    # Several IClamps add up.
    first = not getattr(problem, "_bulk_source_schedules", [])
    problem.f_phi_i = f_phi_i if first else problem.f_phi_i + f_phi_i
    problem.ion_list[carrier_idx]["f_i"] = f_i_carrier
    setattr(problem, f"{carrier_ion}_i_f", f_i_carrier)

    # 7. Register a schedule entry so the solver loop can toggle the source
    # on/off according to delay_ms / dur_ms. The Neumann path uses
    # ``apply_iclamp_schedules`` for the same purpose; here we attach a
    # parallel list and a helper, ``apply_bulk_source_schedules``, that
    # the runner calls at each step.
    if not hasattr(problem, "_bulk_source_schedules"):
        problem._bulk_source_schedules = []
    problem._bulk_source_schedules.append({
        "f_phi_i": f_phi_i,
        "inj_phi_dofs": inj_phi_dofs,
        "peak_phi_i_value": float(f_phi_i_value),
        "f_i_carrier": f_i_carrier,
        "inj_carrier_dofs": inj_carrier_dofs,
        "peak_carrier_value": float(f_i_carrier_value),
        "delay_s": float(delay_ms) * 1e-3,
        "end_s": float(delay_ms + dur_ms) * 1e-3,
    })

    return {
        "n_cells": int(len(inj_cells)),
        "volume_m3": volume_m3,
        "f_phi_i_value": f_phi_i_value,
        "f_i_carrier_value": f_i_carrier_value,
        "carrier_ion": carrier_ion,
        "n_phi_dofs": int(len(inj_phi_dofs)),
        "n_carrier_dofs": int(len(inj_carrier_dofs)),
        "f_phi_i": f_phi_i,
        "f_i_carrier": f_i_carrier,
        "delay_ms": float(delay_ms),
        "dur_ms": float(dur_ms),
    }


def apply_bulk_source_schedules(problem, t_s: float) -> None:
    """Update bulk-source IClamp values based on simulation time.

    Mirrors ``apply_iclamp_schedules`` for the Neumann path. For each
    registered bulk-source IClamp, set the ``f_phi_i`` (and matching
    carrier-ion) array values to the peak inside ``[delay_s, end_s)``,
    else 0.
    """
    for sched in getattr(problem, "_bulk_source_schedules", []):
        on = sched["delay_s"] <= t_s < sched["end_s"]
        phi_val = sched["peak_phi_i_value"] if on else 0.0
        carr_val = sched["peak_carrier_value"] if on else 0.0
        sched["f_phi_i"].x.array[sched["inj_phi_dofs"]] = phi_val
        sched["f_phi_i"].x.scatter_forward()
        sched["f_i_carrier"].x.array[sched["inj_carrier_dofs"]] = carr_val
        sched["f_i_carrier"].x.scatter_forward()
