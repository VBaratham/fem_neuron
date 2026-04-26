"""Unit tests for the line-source approximation V_e postprocessor."""

from __future__ import annotations

import numpy as np
import pytest


def test_line_source_matches_point_source_in_far_field():
    """For r >> L, LSA should reduce to V = I/(4πσr)."""
    from fem_neuron._validation import line_source_potential

    # Single 100-µm line source along z, centered at origin
    p1 = np.array([[0.0, 0.0, -50.0]])
    p2 = np.array([[0.0, 0.0, +50.0]])
    I_seg = np.array([[1.0]])               # 1 nA, 1 timestep

    sigma = 0.3
    for r_um in [1000.0, 5000.0, 10000.0]:  # r >> 100 µm
        probes = np.array([[r_um, 0.0, 0.0]])
        V_lsa = line_source_potential(probes, p1, p2, I_seg, sigma_S_per_m=sigma)
        # Point-source V = I/(4πσr); I=1e-9 A, r in m
        V_pt = 1e-9 / (4.0 * np.pi * sigma * r_um * 1e-6)
        assert np.isclose(V_lsa[0, 0], V_pt, rtol=0.01), (
            f"r={r_um} µm: LSA={V_lsa[0,0]:.4e} vs point-source={V_pt:.4e}"
        )


def test_line_source_zero_current_zero_potential():
    """Zero membrane current → zero V_e everywhere, regardless of geometry."""
    from fem_neuron._validation import line_source_potential

    p1 = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 50.0]])
    p2 = np.array([[0.0, 0.0, 100.0], [50.0, 0.0, 50.0]])
    I_seg = np.zeros((2, 5))

    probes = np.array([[100.0, 0.0, 0.0], [0.0, 100.0, 50.0]])
    V_e = line_source_potential(probes, p1, p2, I_seg)
    assert np.allclose(V_e, 0.0)


def test_line_source_superposition_two_segments():
    """V_e from two segments should equal sum of individual contributions."""
    from fem_neuron._validation import line_source_potential

    p1_a = np.array([[0.0, 0.0, -50.0]])
    p2_a = np.array([[0.0, 0.0, +50.0]])
    p1_b = np.array([[0.0, 100.0, -50.0]])
    p2_b = np.array([[0.0, 100.0, +50.0]])
    I_seg = np.array([[1.0]])

    probe = np.array([[50.0, 50.0, 0.0]])
    V_a = line_source_potential(probe, p1_a, p2_a, I_seg)
    V_b = line_source_potential(probe, p1_b, p2_b, I_seg)
    V_combined = line_source_potential(
        probe,
        np.vstack([p1_a, p1_b]),
        np.vstack([p2_a, p2_b]),
        np.vstack([I_seg, I_seg]),
    )
    assert np.isclose(V_combined[0, 0], V_a[0, 0] + V_b[0, 0])


def test_line_source_charge_conservation_far_field_zero():
    """Two opposing currents (sum to zero) at the same point → V_e = 0
    in the far field. Tests sign convention is consistent."""
    from fem_neuron._validation import line_source_potential

    # Two coincident segments with opposite currents
    p1 = np.array([[0.0, 0.0, -50.0], [0.0, 0.0, -50.0]])
    p2 = np.array([[0.0, 0.0, +50.0], [0.0, 0.0, +50.0]])
    I_seg = np.array([[1.0], [-1.0]])

    probe = np.array([[5000.0, 0.0, 0.0]])
    V_e = line_source_potential(probe, p1, p2, I_seg)
    assert np.isclose(V_e[0, 0], 0.0, atol=1e-15)
