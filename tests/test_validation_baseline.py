"""Cross-check that the analytic and NEURON references agree for a passive cylinder.

If this test passes, we have a trustworthy gold standard for tier-0 / tier-1
validation of the FEM backend (which doesn't enter this test at all)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from fem_neuron._validation import (
    sealed_cylinder_steady_state_voltage_mV,
    space_constant_um,
    tau_m_ms,
)


@pytest.mark.parametrize(
    "L_um, d_um, Ra, Rm",
    [
        (1000.0, 2.0, 100.0, 10_000.0),     # ~1 space constant of cable
        (500.0,  4.0, 80.0,  20_000.0),
        (2000.0, 1.0, 150.0, 30_000.0),
    ],
)
def test_neuron_steady_state_matches_analytic(L_um, d_um, Ra, Rm):
    """At steady state, NEURON's V(x) should match the analytic formula."""
    pytest.importorskip("neuron")
    from fem_neuron._validation.neuron_ref import simulate_passive_cylinder_step

    Cm = 1.0
    tau_ms = tau_m_ms(Rm, Cm)
    # Run long enough that we are well into steady state.
    t_stop = max(200.0, 30.0 * tau_ms)
    res = simulate_passive_cylinder_step(
        L_um=L_um, d_um=d_um, Ra_ohm_cm=Ra, Rm_ohm_cm2=Rm, Cm_uF_cm2=Cm,
        nseg=201, I0_nA=0.1,
        t_inj_start_ms=1.0, t_inj_end_ms=t_stop, t_stop_ms=t_stop,
    )

    v_analytic = np.array([
        sealed_cylinder_steady_state_voltage_mV(
            x_um=x, I0_nA=0.1, d_um=d_um, L_um=L_um, Ra_ohm_cm=Ra, Rm_ohm_cm2=Rm,
        )
        for x in res.x_um
    ])

    rel_err = np.abs(res.v_steady_mV - v_analytic) / np.maximum(np.abs(v_analytic), 1e-9)
    # NEURON's spatial discretization with nseg=201 should be well below 1% RMS.
    assert rel_err.max() < 1e-2, (
        f"max relative error {rel_err.max():.4e} between NEURON and analytic\n"
        f"  NEURON V    : {res.v_steady_mV}\n"
        f"  analytic V  : {v_analytic}\n"
    )


def test_space_constant_units():
    """λ = sqrt(d R_m / (4 R_a)). Sanity check with hand-computed values."""
    # d=2 µm = 2e-4 cm, R_m=10000 Ω·cm², R_a=100 Ω·cm.
    # λ = sqrt(2e-4 * 10000 / 400) cm = sqrt(5e-3) cm ≈ 0.0707 cm = 707 µm
    lam = space_constant_um(d_um=2.0, Ra_ohm_cm=100.0, Rm_ohm_cm2=10_000.0)
    assert math.isclose(lam, 707.1, rel_tol=1e-3)


def test_tau_m_units():
    # τ_m = R_m · C_m = 10000 Ω·cm² × 1 µF/cm² = 10 ms
    assert math.isclose(tau_m_ms(10_000.0, 1.0), 10.0)
