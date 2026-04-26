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


def apply_intracellular_current_injection(
    problem,
    region_predicate: Callable[[np.ndarray], np.ndarray],
    I_inj_nA: float,
) -> dict:
    """Set up a localized intracellular current source on `problem`.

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

    Returns
    -------
    dict with diagnostic info: `n_cells`, `volume_m3`, `current_density_A_per_m3`,
    `n_dofs`, and the new Function `f_phi_i`.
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
    if len(inj_cells) == 0:
        raise ValueError(
            "No ICS cells matched the injection-region predicate. "
            "Check coordinate scaling — predicate receives meters."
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
    volume_m3 = float(dolfinx.fem.assemble_scalar(one_form))
    if volume_m3 <= 0:
        raise ValueError(f"Injection-region volume = {volume_m3}; expected > 0")

    # 3. Use the same function space as phi_i (the last in V_list_ie[0]).
    Vi_phi = problem.V_list_ie[0][problem.N_ions]

    # 4. Compute the source magnitude in cgx's units.
    #
    # cgx's potential equation is normalized by F (Faraday's constant) — see
    # the channel-current term `L -= i_sign/F * (dt*I_ch - C_M*phi_m_prev)
    # * vphi_i * dS`. The bulk source f_phi_i must match: mol / (m³·s)
    # (= current density / F).
    #
    # Sign: cgx's convention is `L -= dt * inner(f_phi_i, vphi_i) * dxi`,
    # which corresponds to a positive f_phi_i = current flowing OUT of
    # ICS (V_m drops). NEURON's IClamp.amp > 0 means INWARD current
    # (V_m rises), so we negate.
    F_const = problem.F.value if hasattr(problem.F, "value") else float(problem.F)
    I_inj_A = I_inj_nA * 1e-9
    source_magnitude = -I_inj_A / (F_const * volume_m3)  # mol/(m³·s)

    # 5. Build the source Function and set its values at the right DOFs.
    f_phi_i = dolfinx.fem.Function(Vi_phi)
    inj_dofs = dolfinx.fem.locate_dofs_topological(Vi_phi, tdim, inj_cells)
    f_phi_i.x.array[inj_dofs] = source_magnitude

    # 6. Wire it into the cgx problem before setup_variational_form runs.
    # (Patched cgx's KNPEMIx_problem now picks up problem.f_phi_i in the
    # potential-equation L form.)
    problem.f_phi_i = f_phi_i

    return {
        "n_cells": int(len(inj_cells)),
        "volume_m3": volume_m3,
        "source_mol_per_m3_per_s": source_magnitude,
        "n_dofs": int(len(inj_dofs)),
        "f_phi_i": f_phi_i,
    }
