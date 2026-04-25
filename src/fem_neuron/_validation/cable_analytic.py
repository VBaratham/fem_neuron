"""Closed-form solutions of the 1D passive cable equation.

Conventions follow NEURON: lengths in microns, R_a in Ω·cm, R_m in Ω·cm²,
C_m in µF/cm², voltages in mV, currents in nA, time in ms. We do conversions
at the function boundary to keep formulas readable in their natural units.

References
----------
Rall, W. (1962), *Theory of physiological properties of dendrites*, Ann. NY
Acad. Sci. 96:1071-1092. The sealed-end finite-cable formulas are standard;
see also Koch, *Biophysics of Computation* (1999), Ch. 2.
"""

from __future__ import annotations

import math


def space_constant_um(d_um: float, Ra_ohm_cm: float, Rm_ohm_cm2: float) -> float:
    """Electrotonic space constant λ = sqrt(d R_m / (4 R_a)), in microns.

    Derived from the 1D cable equation with the cylinder simplification: a
    cylinder of diameter d, axial resistivity R_a, specific membrane resistance R_m.
    """
    d_cm = d_um * 1e-4
    lam_cm = math.sqrt(d_cm * Rm_ohm_cm2 / (4.0 * Ra_ohm_cm))
    return lam_cm * 1e4


def input_resistance_megohm(
    d_um: float,
    L_um: float,
    Ra_ohm_cm: float,
    Rm_ohm_cm2: float,
) -> float:
    """Input resistance R_in [MΩ] of a finite sealed-end cylinder, current at x=0.

    R_in = R_∞ · coth(L/λ),  where R_∞ = sqrt(r_m · r_a) and
        r_a = 4 R_a / (π d²)   [Ω/cm]   (axial resistance per unit length)
        r_m = R_m / (π d)      [Ω·cm]   (membrane resistance × unit length)
    """
    d_cm = d_um * 1e-4
    L_cm = L_um * 1e-4
    r_a = 4.0 * Ra_ohm_cm / (math.pi * d_cm * d_cm)
    r_m = Rm_ohm_cm2 / (math.pi * d_cm)
    R_inf_ohm = math.sqrt(r_m * r_a)
    lam_cm = math.sqrt(r_m / r_a)
    R_in_ohm = R_inf_ohm / math.tanh(L_cm / lam_cm)
    return R_in_ohm * 1e-6


def sealed_cylinder_steady_state_voltage_mV(
    x_um: float,
    I0_nA: float,
    d_um: float,
    L_um: float,
    Ra_ohm_cm: float,
    Rm_ohm_cm2: float,
) -> float:
    """Steady-state V(x) for a finite sealed-end cylinder, current I0 injected at x=0.

    V(x) = R_∞ · I_0 · cosh((L − x)/λ) / sinh(L/λ),  in mV when I_0 is in nA.

    Boundary conditions: dV/dx|_{x=L} = 0 (sealed end), and the injected
    current I_0 enters at x=0. V is measured relative to E_L (so V=0 at rest).
    """
    if not 0.0 <= x_um <= L_um:
        raise ValueError(f"x_um={x_um} must be in [0, {L_um}]")
    d_cm = d_um * 1e-4
    L_cm = L_um * 1e-4
    x_cm = x_um * 1e-4
    r_a = 4.0 * Ra_ohm_cm / (math.pi * d_cm * d_cm)
    r_m = Rm_ohm_cm2 / (math.pi * d_cm)
    R_inf_ohm = math.sqrt(r_m * r_a)
    lam_cm = math.sqrt(r_m / r_a)
    R_inf_megohm = R_inf_ohm * 1e-6
    return R_inf_megohm * I0_nA * math.cosh((L_cm - x_cm) / lam_cm) / math.sinh(L_cm / lam_cm)


def tau_m_ms(Rm_ohm_cm2: float, Cm_uF_cm2: float) -> float:
    """Membrane time constant τ_m = R_m · C_m, in ms."""
    return Rm_ohm_cm2 * Cm_uF_cm2 * 1e-3
