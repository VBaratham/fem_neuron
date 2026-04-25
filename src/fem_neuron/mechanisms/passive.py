"""Passive leak channel — `I = g_leak * (phi_M - E_leak)` per membrane facet.

This is the FEM equivalent of NEURON's `pas` mechanism: a constant-
conductance, constant-reversal-potential current. Independent of any
gating or ion concentrations.

Conductance and reversal-potential conventions follow KNP-EMI's SI
internals:
    g_leak [S/m^2]       (NEURON's `g_pas` is in S/cm^2; multiply by 1e4)
    e_leak [V]           (NEURON's `e_pas` is in mV; divide by 1000)

PassiveLeak subclasses cgx's KNP-EMI `IonicModel` ABC. KNP-EMI is multi-ion
by construction; for a *cable-equation passive* mechanism we route all the
leak current through one chosen ion (default Cl, since Cl carries no
voltage-gated current in HH) so the membrane current density on each
facet is exactly `g_leak * (phi_m - e_leak)` and is decoupled from the
Nernst potentials of the other ions. Concentrations of the chosen ion
will drift slowly as leak current carries those ions across the
membrane, but on M1 timescales (a few τ_m = C_m / g_leak) the drift is
negligible.

To use this with cgx's KNPEMI problem, also zero the per-ion leak
conductances on the problem (`g_Na_leak.value = 0`, etc.) so cgx's
built-in HH leak doesn't double-count once HH or other mechanisms are
attached. With only PassiveLeak attached, the per-ion leaks aren't
read at all — but they're still there in `ion['g_leak']`, so making
them explicit zeros avoids surprises.
"""

from __future__ import annotations

from CGx.KNPEMI.KNPEMIx_ionic_model import IonicModel as _KNPEMIIonicModel


class PassiveLeak(_KNPEMIIonicModel):
    """Constant-conductance leak channel for cgx's KNP-EMI module.

    Returns the membrane channel-current density:

        I_ch = g_leak * (phi_m_prev - e_leak)         [A/m^2]

    on the facets matching `tags` for the ion with `ion_name`. Returns
    zero for all other ions and tags.

    Parameters
    ----------
    KNPEMIx_problem : CGx.KNPEMI.KNPEMIx_problem.ProblemKNPEMI
        The KNP-EMI problem instance this mechanism attaches to.
    g_leak : float
        Specific leak conductance [S/m^2].
    e_leak : float
        Leak reversal potential [V].
    ion_name : str
        Which ion in `problem.ion_list` carries the leak current.
        Default "Cl" — Cl has no voltage-gated component in any cgx
        model, so it's the cleanest carrier.
    tags : tuple | int | None
        Membrane tag(s) where the leak applies. None → all gamma_tags.
    """

    def __init__(
        self,
        KNPEMIx_problem,
        g_leak: float,
        e_leak: float,
        ion_name: str = "Cl",
        tags: int | tuple | None = None,
    ):
        super().__init__(KNPEMIx_problem, tags)
        self.g_leak = float(g_leak)
        self.e_leak = float(e_leak)
        self.ion_name = ion_name
        self._ion_idx = None  # resolved in _init()

    def _init(self):
        names = [ion["name"] for ion in self.problem.ion_list]
        try:
            self._ion_idx = names.index(self.ion_name)
        except ValueError as exc:
            raise ValueError(
                f"PassiveLeak ion_name={self.ion_name!r} not in problem.ion_list "
                f"(available: {names})"
            ) from exc

    def __str__(self):
        return f"PassiveLeak(g={self.g_leak} S/m², e={self.e_leak * 1000:.2f} mV, ion={self.ion_name})"

    def _eval(self, ion_idx: int):
        if ion_idx != self._ion_idx:
            return self.zero  # base class provides a zero Constant
        return self.g_leak * (self.problem.phi_m_prev - self.e_leak)
