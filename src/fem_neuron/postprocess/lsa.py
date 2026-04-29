"""Line-source approximation for V_e (Holt & Koch, 1999).

Each NEURON segment is treated as a finite line of uniform current density.
The closed-form integral of a 1/r monopole kernel along the line gives the
extracellular potential at a probe point — which we then sum across all
segments. Everything here is pure numpy and broadcasts over time on the
inner axis.

This module imports only numpy by design, so the same function works on a
NEURON ``i_membrane_`` recording or on any other (n_t, n_seg) trace + a
matching set of segment endpoints.
"""
from __future__ import annotations
import numpy as np


def lsa_v_e_uV(
    i_seg_nA: np.ndarray,
    seg_endpoints_um: np.ndarray,
    probe_xyz_um: np.ndarray,
    sigma_S_per_m: float = 0.3,
) -> np.ndarray:
    """Line-source approximation V_e at probe points.

    Parameters
    ----------
    i_seg_nA : (n_t, n_seg) array
        Membrane current per segment in nanoamps (NEURON's i_membrane_).
    seg_endpoints_um : (n_seg, 2, 3) array
        Start and end 3D coordinates of each segment in microns.
    probe_xyz_um : (n_probes, 3) array
        Probe positions in microns.
    sigma_S_per_m : float, default 0.3
        Extracellular medium conductivity.

    Returns
    -------
    (n_t, n_probes) array
        V_e at each probe, in microvolts.
    """
    i_seg_A = np.asarray(i_seg_nA, dtype=np.float64) * 1e-9       # (T, S)
    pts_m = np.asarray(seg_endpoints_um, dtype=np.float64) * 1e-6  # (S, 2, 3)
    probes_m = np.asarray(probe_xyz_um, dtype=np.float64) * 1e-6   # (P, 3)

    starts = pts_m[:, 0, :]                # (S, 3)
    seg_vec = pts_m[:, 1, :] - starts      # (S, 3)
    L = np.linalg.norm(seg_vec, axis=1)    # (S,)
    L_safe = np.where(L > 0, L, 1.0)
    axis = seg_vec / L_safe[:, None]       # (S, 3) — undefined for L==0 but
                                           #         masked out below

    # Per (probe, segment): axial offset d (probe projection onto segment
    # axis, measured from the segment's start point) and perpendicular
    # distance r_perp.
    rel = probes_m[:, None, :] - starts[None, :, :]              # (P, S, 3)
    d = np.einsum("psi,si->ps", rel, axis)                        # (P, S)
    perp = rel - d[..., None] * axis[None, :, :]
    r_perp = np.linalg.norm(perp, axis=2)                         # (P, S)
    r_perp = np.maximum(r_perp, 1e-9)  # avoid log(0) when probe sits on axis

    eps = 1e-30
    num = np.sqrt((d - L_safe) ** 2 + r_perp ** 2) + L_safe - d
    den = np.sqrt(d ** 2 + r_perp ** 2) - d
    log_term = np.log(np.maximum(num, eps) / np.maximum(den, eps))  # (P, S)

    coef = np.where(L > 0, 1.0 / (4.0 * np.pi * sigma_S_per_m * L_safe), 0.0)

    # V_e_V[t, p] = Σ_s i_seg_A[t, s] * coef[s] * log_term[p, s]
    v_e_V = np.einsum("ts,s,ps->tp", i_seg_A, coef, log_term)
    return v_e_V * 1e6  # → µV
