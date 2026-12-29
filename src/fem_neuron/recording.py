"""Unified V_e recording for NEURON-shim parity.

``record_v_e(h, probes_um)`` returns an object whose ``.read()`` yields a
``(n_t, n_probes)`` µV array, regardless of whether ``h`` came from
``from neuron import h`` or ``from fem_neuron import h``.

NEURON path
-----------
Enables ``cvode.use_fast_imem(1)`` and records ``seg._ref_i_membrane_``
for every segment of every section. Segment endpoints are interpolated
from the section's ``pt3d`` polyline; sections without pt3d default to a
straight line along z from ``(0,0,0)`` to ``(0,0,L)``. ``.read()`` then
applies the Holt-Koch line-source approximation
(``fem_neuron.postprocess.lsa.lsa_v_e_uV``).

fem_neuron path
---------------
Calls ``h._register_v_e_probes(probes_um)``; the shim forwards those
positions to ``CellScenario.probe_positions_um`` and the FEM solver
snaps each probe to the nearest ECS DOF (excluding membrane DOFs, whose
``phi_e`` is the *outer* side and not what we want here). After
``h.continuerun(...)`` finishes, ``.read()`` reads the snapped trace
back from ``h._last_v_e_xt_V``.

Both paths return identical units (µV). The line-source approximation
treats segments as 1-D lines of uniform current density and is exact in
the homogeneous-conductor limit; the FEM solve is the 3-D KNP-EMI
truth, including ECS boundary effects, ion gradients, etc.
"""
from __future__ import annotations
from typing import Iterable, Sequence
import numpy as np

from fem_neuron.postprocess.lsa import lsa_v_e_uV


def record_v_e(h, probes_um: Iterable[Sequence[float]],
               *, sigma_S_per_m: float | None = None) -> "_VeRecorder":
    """Register V_e recording for the next continuerun.

    Parameters
    ----------
    h : object
        Either ``neuron.h`` or ``fem_neuron.h``.
    probes_um : iterable of (x, y, z) tuples in microns
        Probe positions in the same coordinate frame as section ``pt3d``.
    sigma_S_per_m : float, optional
        Extracellular conductivity for the line-source approximation
        (NEURON path only). Default: cgx's effective σ_e at the
        scenario's resting Na/K/Cl concentrations
        (``cgx_sigma_e_S_per_m()`` ≈ 1.74 S/m), so NEURON-LSA and FEM
        are using the same conductivity. The LFP literature's standard
        value of 0.3 S/m would over-predict V_e by ~6× — pass it
        explicitly if you want to compare against literature numbers.
    """
    if sigma_S_per_m is None:
        from fem_neuron._validation.line_source import cgx_sigma_e_S_per_m
        sigma_S_per_m = cgx_sigma_e_S_per_m()
    probes = np.asarray(list(probes_um), dtype=np.float64).reshape(-1, 3)
    if hasattr(h, "_register_v_e_probes"):
        h._register_v_e_probes(probes)
        return _FemRecorder(h)
    return _NeuronRecorder(h, probes, sigma_S_per_m)


class _VeRecorder:
    def read(self) -> np.ndarray:
        raise NotImplementedError

    def read_imem_nA(self) -> "np.ndarray | None":
        """Per-segment membrane current trace (n_t × n_seg, nA), if the
        recorder has it. NEURON-side: yes. fem_neuron-side: returns
        None — the FEM solve doesn't naturally produce a per-segment
        i_membrane vector."""
        return None

    def read_v_m_mV(self) -> "np.ndarray | None":
        """Per-segment membrane potential trace (n_t × n_seg, mV), if
        the recorder has it. NEURON-side: yes. fem_neuron-side: None."""
        return None

    @property
    def seg_endpoints_um(self) -> "np.ndarray | None":
        """(n_seg, 2, 3) start/end points of each segment in µm. None
        on the fem_neuron side."""
        return None


class _FemRecorder(_VeRecorder):
    def __init__(self, h):
        self._h = h

    def read(self) -> np.ndarray:
        v_e = self._h._last_v_e_xt_V
        if v_e is None:
            raise RuntimeError(
                "fem_neuron didn't write V_e probe data — was h.continuerun "
                "called after record_v_e? Is the shim's branched-cell path "
                "active?"
            )
        # cgx stores probes-first ``(n_probes, n_t)``; everywhere else in
        # the runner we use time-first ``(n_t, n_probes)`` (matches
        # ``lsa_v_e_uV``'s output).
        return np.asarray(v_e).T * 1e6  # V → µV


class _NeuronRecorder(_VeRecorder):
    def __init__(self, h, probes_um: np.ndarray, sigma_S_per_m: float):
        self._h = h
        self._probes_um = probes_um
        self._sigma = sigma_S_per_m

        # Enable per-segment fast i_membrane.
        cv = h.CVode()
        cv.use_fast_imem(1)

        # Sections without 3D points (Hay 2011's axon stubs) would all land
        # at the origin; place them where the FEM mesh has them.
        if any(int(sec.n3d()) == 0 for sec in h.allsec()):
            h.define_shape()

        seg_vecs: list = []
        v_vecs: list = []
        endpoints: list[np.ndarray] = []
        for sec in h.allsec():
            n = int(sec.nseg)
            for i, seg in enumerate(sec):
                vec = h.Vector().record(seg._ref_i_membrane_)
                seg_vecs.append(vec)
                v_vecs.append(h.Vector().record(seg._ref_v))
                endpoints.append(_seg_endpoints_um(sec, i, n))
        self._seg_vecs = seg_vecs
        self._v_vecs = v_vecs
        self._endpoints_um = np.stack(endpoints, axis=0) if endpoints else \
            np.zeros((0, 2, 3), dtype=np.float64)

    def _imem_matrix_nA(self) -> np.ndarray:
        """(n_t, n_seg) array of i_membrane in nA, materialised once
        from the per-segment Vector recordings. Cached on the
        recorder so ``read()`` and ``read_imem_nA()`` share the same
        snapshot.
        """
        if not self._seg_vecs:
            return np.zeros((0, 0), dtype=np.float64)
        cached = getattr(self, "_imem_cache", None)
        if cached is not None and cached.shape[0] == len(self._seg_vecs[0]):
            return cached
        n_t = len(self._seg_vecs[0])
        n_seg = len(self._seg_vecs)
        i_mat = np.empty((n_t, n_seg), dtype=np.float64)
        for j, vec in enumerate(self._seg_vecs):
            i_mat[:, j] = vec.to_python()
        self._imem_cache = i_mat
        return i_mat

    def read(self) -> np.ndarray:
        if not self._seg_vecs:
            raise RuntimeError("no segments to record from")
        i_mat = self._imem_matrix_nA()
        return lsa_v_e_uV(
            i_mat, self._endpoints_um, self._probes_um,
            sigma_S_per_m=self._sigma,
        )

    def read_imem_nA(self) -> np.ndarray:
        return self._imem_matrix_nA()

    def read_v_m_mV(self) -> np.ndarray:
        if not self._v_vecs:
            return np.zeros((0, 0), dtype=np.float64)
        n_t = len(self._v_vecs[0])
        n_seg = len(self._v_vecs)
        v_mat = np.empty((n_t, n_seg), dtype=np.float64)
        for j, vec in enumerate(self._v_vecs):
            v_mat[:, j] = vec.to_python()
        return v_mat

    @property
    def seg_endpoints_um(self) -> np.ndarray:
        return self._endpoints_um


def _seg_endpoints_um(sec, seg_idx: int, n_seg: int) -> np.ndarray:
    """Compute (start, end) 3D coordinates (µm) of segment ``seg_idx``.

    Segment ``i`` of an ``nseg=N`` section spans normalized arc-length
    ``[i/N, (i+1)/N]``; we interpolate that range against the section's
    pt3d polyline. Sections without pt3d default to a straight line
    along z from ``(0,0,0)`` to ``(0,0,L)``.
    """
    n_pts = int(sec.n3d())
    if n_pts < 2:
        L = float(sec.L)
        z_lo = (seg_idx / n_seg) * L
        z_hi = ((seg_idx + 1) / n_seg) * L
        return np.array([[0.0, 0.0, z_lo], [0.0, 0.0, z_hi]], dtype=np.float64)
    pts = np.array(
        [[sec.x3d(i), sec.y3d(i), sec.z3d(i)] for i in range(n_pts)],
        dtype=np.float64,
    )
    arc = np.array([sec.arc3d(i) for i in range(n_pts)], dtype=np.float64)
    L = float(arc[-1])
    arc_lo = (seg_idx / n_seg) * L
    arc_hi = ((seg_idx + 1) / n_seg) * L
    out = np.array([
        [np.interp(arc_lo, arc, pts[:, k]) for k in range(3)],
        [np.interp(arc_hi, arc, pts[:, k]) for k in range(3)],
    ], dtype=np.float64)
    return out
