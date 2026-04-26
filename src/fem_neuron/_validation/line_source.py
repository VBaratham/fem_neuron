"""Line-source approximation (LSA) for V_e — postprocessor over any
simulator's per-segment transmembrane currents.

The LSA (Holt & Koch 1999) treats each cable segment's transmembrane
current I_k(t) as a uniform line source along the segment's centerline,
embedded in an infinite homogeneous medium of conductivity sigma:

    V_e(r_e, t) = (1 / (4π σ)) Σ_k (I_k(t) / L_k) * F_k(r_e)

where F_k is the closed-form line integral

    F_k = log( (L_k - h + sqrt((L_k-h)² + r²)) / (-h + sqrt(h² + r²)) )

with h = (r_e - p1)·d̂ the signed distance along the line from p1 and
r the perpendicular distance from r_e to the line.

The LSA is the standard reference for V_e in computational neuroscience
(it's what tools like LFPy use). fem_neuron's full 3D FEM is meant to
improve on it by solving the actual Laplace equation in a structured
ECS instead of integrating line sources in an infinite homogeneous
medium. We expect FEM and LSA to agree at electrode positions far from
the membrane (where line-source is reasonable) and disagree close to
the membrane (where 3D geometry matters).

This module provides:

  - `line_source_potential(probes, p1, p2, I_seg_t, sigma)`: pure-numpy
    closed-form LSA — feed it transmembrane currents from any simulator
    and segment-endpoint coordinates, get V_e(t) at the probes back.
  - `record_neuron_segment_imem(sections)` + `finalize_neuron_recording`:
    helpers to capture per-segment I_m(t) from a NEURON run.
  - `fem_passive_imem_from_vm(scenario, V_m_xt, x_um)`: derive
    per-segment I_m(t) from FEM-recorded V_m on a passive cylinder, by
    multiplying (V_m - E_leak) * g_leak * 2πr * Δz_bin. Used to feed the
    same LSA postprocessor on FEM output, so we can attribute V_e
    differences to (a) different membrane currents vs (b) the LSA's
    infinite-homogeneous-medium assumption.

Postprocessing the existing simulation runs (rather than re-running them
through a comparison tool) keeps the comparison generic across
scenarios — passive, HH, branched morphology — without scenario-specific
harnesses.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SegmentImemRecording:
    """Per-segment transmembrane current trace + endpoint geometry.

    Coordinate convention: this matches whatever 3D coords the source
    simulator was given. For NEURON sections we always pt3dadd the
    cylinder along z before recording.

    `imem_st` is in nA, sampled at the grid in `t_ms`. The sign is
    NEURON's i_membrane_ convention (outward = positive).
    """
    t_ms: np.ndarray              # (n_t,)
    p1_um: np.ndarray             # (n_seg, 3) µm
    p2_um: np.ndarray             # (n_seg, 3) µm
    imem_st: np.ndarray           # (n_seg, n_t) nA


# -----------------------------------------------------------------------------
# NEURON: capture per-segment i_membrane via fast_imem
# -----------------------------------------------------------------------------


def _segment_endpoints_um(sec) -> tuple[np.ndarray, np.ndarray]:
    """Return per-segment (p1, p2) endpoint coords in µm for a NEURON Section."""
    from neuron import h
    n_pt3d = int(h.n3d(sec=sec))
    if n_pt3d < 2:
        raise ValueError(
            f"Section {sec.name()} needs ≥2 pt3d points before recording — "
            f"call h.pt3dadd(...) on it first."
        )
    pts = np.array(
        [[h.x3d(i, sec=sec), h.y3d(i, sec=sec), h.z3d(i, sec=sec)] for i in range(n_pt3d)],
        dtype=np.float64,
    )
    deltas = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(deltas)])
    L = arc[-1] if arc[-1] > 0 else 1.0
    arc_norm = arc / L

    nseg = int(sec.nseg)
    p1 = np.zeros((nseg, 3))
    p2 = np.zeros((nseg, 3))
    for k in range(nseg):
        p1[k] = _interp_pt(arc_norm, pts, k / nseg)
        p2[k] = _interp_pt(arc_norm, pts, (k + 1) / nseg)
    return p1, p2


def _interp_pt(arc_norm: np.ndarray, pts: np.ndarray, x: float) -> np.ndarray:
    if x <= arc_norm[0]:
        return pts[0]
    if x >= arc_norm[-1]:
        return pts[-1]
    j = int(np.searchsorted(arc_norm, x))
    a = (x - arc_norm[j - 1]) / (arc_norm[j] - arc_norm[j - 1])
    return (1 - a) * pts[j - 1] + a * pts[j]


def record_neuron_segment_imem(sections) -> tuple[SegmentImemRecording, list]:
    """Set up i_membrane recording on a list of NEURON Sections.

    Call BEFORE `h.finitialize`. After the run, call
    `finalize_neuron_recording(rec, vec_handles, t_vec)` to populate the
    SegmentImemRecording with the actual current arrays.

    Uses NEURON's fast i_membrane facility (`cvode.use_fast_imem(1)`) which
    exposes `seg._ref_i_membrane_` as the **per-segment total transmembrane
    current in nA** (not mA/cm² density — that's the regular `i_membrane`
    without the trailing underscore). We record it directly in nA; no
    area multiplication needed.

    Bug history: this function previously multiplied by segment area in
    cm² (treating the value as mA/cm²), inflating NEURON's i_mem by a
    factor of (area * 1e6) ≈ 3 for our typical M1 segments. That made
    LSA(NEURON_imem) ~3× larger than reality, which in turn inflated
    the apparent FEM-vs-LSA gap. Caught 2026-04-26 evening by comparing
    integrated transmembrane current across the cable to I_inj.
    """
    from neuron import h

    cvode = h.CVode()
    cvode.use_fast_imem(1)

    p1_all, p2_all = [], []
    vec_handles = []                  # h.Vector per segment (already in nA)
    for sec in sections:
        p1, p2 = _segment_endpoints_um(sec)
        p1_all.append(p1)
        p2_all.append(p2)
        for seg in sec:
            v = h.Vector()
            v.record(seg._ref_i_membrane_)
            vec_handles.append(v)

    p1_um = np.vstack(p1_all)
    p2_um = np.vstack(p2_all)
    rec = SegmentImemRecording(
        t_ms=np.zeros(0),
        p1_um=p1_um,
        p2_um=p2_um,
        imem_st=np.zeros((p1_um.shape[0], 0)),
    )
    return rec, vec_handles


def finalize_neuron_recording(
    rec: SegmentImemRecording, vec_handles: list, t_vec
) -> SegmentImemRecording:
    """Drain h.Vectors into the populated SegmentImemRecording."""
    n_seg = len(vec_handles)
    t_ms = np.asarray(t_vec.to_python(), dtype=np.float64)
    n_t = len(t_ms)
    imem_nA = np.zeros((n_seg, n_t), dtype=np.float64)
    for k, v in enumerate(vec_handles):
        # i_membrane_ from fast_imem is per-segment total current in nA.
        imem_nA[k, :len(v)] = np.asarray(v.to_python())
    return SegmentImemRecording(
        t_ms=t_ms,
        p1_um=rec.p1_um,
        p2_um=rec.p2_um,
        imem_st=imem_nA,
    )


# -----------------------------------------------------------------------------
# FEM: derive per-segment i_membrane from recorded V_m (passive, v0)
# -----------------------------------------------------------------------------


def fem_passive_imem_from_vm(
    *,
    L_um: float,
    radius_um: float,
    g_leak_S_per_m2: float,
    e_leak_mV: float,
    Cm_F_per_m2: float,
    V_m_xt_V: np.ndarray,            # (n_x, n_t) recorded at sample_x_um
    sample_x_um: np.ndarray,         # (n_x,) axial sample positions in µm
    t_s: np.ndarray,                 # (n_t,) time vector in seconds
    n_seg: int = 50,
    include_capacitive: bool = True,
) -> SegmentImemRecording:
    """Build per-segment i_membrane(t) from FEM V_m traces, passive cable.

    Computes i_m = g_leak * (V_m - E_leak) + C_m * dV_m/dt, where the
    capacitive term is essential during fast transients. Result is in
    OUTWARD-positive convention (matching NEURON's i_membrane_), so the
    same `line_source_potential` formula works on this and on a NEURON
    SegmentImemRecording without sign fixes.

    Assumes the cable runs along z from -L/2 to +L/2 (FEM convention)
    and uniform diameter `2 * radius_um`. We linearly interpolate V_m
    onto segment midpoints in z, then multiply through by lateral area
    2πr Δz_bin.
    """
    n_x, n_t = V_m_xt_V.shape
    if sample_x_um.shape[0] != n_x:
        raise ValueError(
            f"sample_x_um and V_m_xt_V shape mismatch: {sample_x_um.shape} vs {V_m_xt_V.shape}"
        )

    dz_um = L_um / n_seg
    z_mid_um = (np.arange(n_seg) + 0.5) * dz_um - L_um / 2.0
    sample_z_um = sample_x_um - L_um / 2.0
    order = np.argsort(sample_z_um)
    z_sorted = sample_z_um[order]
    V_sorted = V_m_xt_V[order]

    V_m_seg = np.zeros((n_seg, n_t), dtype=np.float64)
    for ti in range(n_t):
        V_m_seg[:, ti] = np.interp(z_mid_um, z_sorted, V_sorted[:, ti])

    e_leak_V = e_leak_mV * 1e-3
    i_m_density = g_leak_S_per_m2 * (V_m_seg - e_leak_V)

    if include_capacitive and n_t > 1:
        # dV/dt via centered differences (forward at t=0, backward at t=-1)
        dVdt = np.zeros_like(V_m_seg)
        dt_s = np.diff(t_s)
        # Use centered diff inside, one-sided at edges
        dVdt[:, 1:-1] = (V_m_seg[:, 2:] - V_m_seg[:, :-2]) / (t_s[2:] - t_s[:-2])[None, :]
        dVdt[:, 0] = (V_m_seg[:, 1] - V_m_seg[:, 0]) / dt_s[0]
        dVdt[:, -1] = (V_m_seg[:, -1] - V_m_seg[:, -2]) / dt_s[-1]
        i_m_density = i_m_density + Cm_F_per_m2 * dVdt

    r_m = radius_um * 1e-6
    dz_m = dz_um * 1e-6
    area_m2 = 2.0 * np.pi * r_m * dz_m
    imem_A = i_m_density * area_m2
    imem_nA = imem_A * 1e9

    p1_um = np.zeros((n_seg, 3))
    p2_um = np.zeros((n_seg, 3))
    p1_um[:, 2] = z_mid_um - dz_um / 2.0
    p2_um[:, 2] = z_mid_um + dz_um / 2.0

    return SegmentImemRecording(
        t_ms=t_s * 1e3,
        p1_um=p1_um,
        p2_um=p2_um,
        imem_st=imem_nA,
    )


# -----------------------------------------------------------------------------
# σ_e helper — compute the Nernst-Einstein effective ECS conductivity that
# cgx KNP-EMI uses internally.
# -----------------------------------------------------------------------------


def cgx_sigma_e_S_per_m(
    *,
    c_Na_e_mol_per_m3: float = 140.0,
    c_K_e_mol_per_m3: float = 4.0,
    c_Cl_e_mol_per_m3: float = 134.0,
    D_Na: float = 1.33e-9,
    D_K: float = 1.96e-9,
    D_Cl: float = 2.03e-9,
    T_K: float = 300.0,
    F_C_per_mol: float = 96485.0,
    R_J_per_mol_K: float = 8.314,
) -> float:
    """Effective ECS conductivity used by cgx KNP-EMI: σ_e = (F²/RT) Σ z²·D·c.

    Defaults match cgx's hard-coded D values and the standard ECS concentrations
    used in our M1 scenarios. For physiological brain ECS, ~1.74 S/m — about 6×
    higher than the 0.3 S/m typically used for LSA in the LFP literature.
    Use this to seed `line_source_potential(..., sigma_S_per_m=...)` when you
    want LSA-vs-FEM comparisons to be apples-to-apples on conductivity.
    """
    coef = F_C_per_mol ** 2 / (R_J_per_mol_K * T_K)
    sum_z2_D_c = (
        D_Na * c_Na_e_mol_per_m3       # z=+1
        + D_K * c_K_e_mol_per_m3       # z=+1
        + D_Cl * c_Cl_e_mol_per_m3     # z=-1, z²=1
    )
    return coef * sum_z2_D_c


# -----------------------------------------------------------------------------
# Closed-form line-source kernel
# -----------------------------------------------------------------------------


def line_source_potential(
    probe_xyz_um: np.ndarray,
    p1_um: np.ndarray,
    p2_um: np.ndarray,
    imem_nA: np.ndarray,
    sigma_S_per_m: float = 0.3,
    r_min_um: float = 1.0,
) -> np.ndarray:
    """Closed-form line-source V_e at probe positions.

    Parameters
    ----------
    probe_xyz_um : (P, 3) probe coords (µm).
    p1_um, p2_um : (S, 3) segment endpoint coords (µm).
    imem_nA : (S, T) per-segment transmembrane current (nA, outward-positive).
    sigma_S_per_m : extracellular conductivity (default 0.3 S/m).
    r_min_um : exclusion radius (µm) for probes very close to a segment.

    Returns
    -------
    V_e_PT : (P, T) extracellular potential (volts).
    """
    p1 = np.asarray(p1_um, dtype=np.float64) * 1e-6
    p2 = np.asarray(p2_um, dtype=np.float64) * 1e-6
    probes = np.asarray(probe_xyz_um, dtype=np.float64) * 1e-6
    I = np.asarray(imem_nA, dtype=np.float64) * 1e-9

    L_seg = np.linalg.norm(p2 - p1, axis=1)
    L_safe = np.where(L_seg > 0, L_seg, 1.0)
    d_hat = (p2 - p1) / L_safe[:, None]

    diff = probes[:, None, :] - p1[None, :, :]
    h = np.einsum("psi,si->ps", diff, d_hat)
    r2 = np.sum(diff * diff, axis=-1) - h * h
    r2 = np.maximum(r2, (r_min_um * 1e-6) ** 2)

    Lh = L_seg[None, :] - h
    num = Lh + np.sqrt(Lh * Lh + r2)
    den = -h + np.sqrt(h * h + r2)
    den = np.maximum(den, 1e-30)
    F = np.log(num / den)

    coeff = F / (4.0 * np.pi * sigma_S_per_m * L_safe[None, :])
    V_e = coeff @ I
    return V_e
