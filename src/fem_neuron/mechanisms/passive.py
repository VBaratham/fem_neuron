"""Passive leak channel — `I = g_leak * (phi_M - E_leak)` per membrane facet.

This is the FEM equivalent of NEURON's `pas` mechanism: a constant-
conductance, constant-reversal-potential current. Independent of any
gating or ion concentrations.

Conductance and reversal-potential conventions follow EMI's SI internals:
    g_leak [S/m^2]       (NEURON's `g_pas` is in S/cm^2; multiply by 1e4)
    e_leak [V]           (NEURON's `e_pas` is in mV; divide by 1000)

If you need to use NEURON-friendly units, convert at the call site.
"""

from __future__ import annotations

from CGx.EMI.EMIx_ionic_model import IonicModel as _EMIIonicModel


class PassiveLeak(_EMIIonicModel):
    """Constant-conductance leak channel for cgx's EMI module.

    Returns the membrane channel-current density:

        I_ch = g_leak * (phi_M - e_leak)         [A/m^2]

    Parameters
    ----------
    EMIx_problem : CGx.EMI.EMIx_problem.ProblemEMI
        The cgx EMI problem instance this mechanism attaches to.
    g_leak : float
        Specific leak conductance [S/m^2].
    e_leak : float
        Leak reversal potential [V].
    tags : int | tuple | None
        Membrane tag(s) where the leak applies. None → all gamma_tags.
    """

    def __init__(
        self,
        EMIx_problem,
        g_leak: float,
        e_leak: float,
        tags: int | tuple | None = None,
    ):
        super().__init__(EMIx_problem, tags)
        self.g_leak = float(g_leak)
        self.e_leak = float(e_leak)

    def _init(self):
        # No state to initialize — leak has no gating variables.
        pass

    def __str__(self):
        return f"PassiveLeak(g={self.g_leak} S/m², e={self.e_leak * 1000:.2f} mV)"

    def _eval(self):
        return self.g_leak * (self.problem.phi_M - self.e_leak)
