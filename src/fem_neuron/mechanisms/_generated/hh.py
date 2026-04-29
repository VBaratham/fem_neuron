"""GENERATED — do not edit manually.

Source:    /opt/anaconda3/envs/fem_neuron-env/lib/python3.11/site-packages/neuron/.data/share/modfile/hh.mod
Suffix:    hh
STATE:     m, h, n
Ions:      na, k
Generated: 2026-04-27 21:52:43 UTC

Re-generate with::

    python -m fem_neuron.compile_mods <dir-with-mod-files>
"""

from __future__ import annotations

import dolfinx as dfx
import numpy as np
import ufl

from CGx.KNPEMI.KNPEMIx_ionic_model import IonicModel

def vtrap(x, y):
    """Translated NMODL FUNCTION vtrap."""
    return np.where(np.abs(x/y)<1e-6, y*(1-x/y/2), x/(np.exp(x/y)-1))

def rates(v, celsius):
    """Translated NMODL PROCEDURE rates. Returns assigned vars as a dict."""
    q10 = 3**((celsius-6.3)/10)
    alpha = .1*vtrap(-(v+40), 10)
    beta = 4*np.exp(-(v+65)/18)
    sum = alpha+beta
    mtau = 1/(q10*sum)
    minf = alpha/sum
    alpha = .07*np.exp(-(v+65)/20)
    beta = 1/(np.exp(-(v+35)/10)+1)
    sum = alpha+beta
    htau = 1/(q10*sum)
    hinf = alpha/sum
    alpha = .01*vtrap(-(v+55), 10)
    beta = .125*np.exp(-(v+65)/80)
    sum = alpha+beta
    ntau = 1/(q10*sum)
    ninf = alpha/sum
    return {"hinf": hinf, "htau": htau, "minf": minf, "mtau": mtau, "ninf": ninf, "ntau": ntau}

class HhGenerated(IonicModel):
    """Generated IonicModel for NMODL SUFFIX `hh`."""

    def __init__(self, problem, *, tags=None, gnabar=0.12, gkbar=0.036, gl=0.0003, el=-54.3, ena=50.0, ek=-77.0, reversal_source="nmodl_assigned", nonspecific_carrier="Cl", celsius=6.3, time_steps_ODE=25):
        super().__init__(problem, tags)
        self.gnabar = float(gnabar)  # S/cm2
        self._gnabar_si = self.gnabar * 10000.0  # S/cm2 -> SI
        self.gkbar = float(gkbar)  # S/cm2
        self._gkbar_si = self.gkbar * 10000.0  # S/cm2 -> SI
        self.gl = float(gl)  # S/cm2
        self._gl_si = self.gl * 10000.0  # S/cm2 -> SI
        self.el = float(el)  # mV
        self._el_si = self.el * 0.001  # mV -> SI
        # ena, ek: NEURON hh.mod's USEION declarations don't bind these to
        # any specific value; they default to whatever the surrounding
        # script sets (often 50/-77). With ``reversal_source ==
        # "nmodl_assigned"`` (default) we use the values passed in here,
        # matching NEURON's cell-script convention. With ``"nernst"`` we
        # fall through to ``ion['E']`` which cgx computes from per-ion
        # concentrations (different model: drifts as concentrations
        # change, suitable for KNP-EMI long-timescale runs).
        self.ena = float(ena)  # mV
        self._ena_si = self.ena * 0.001
        self.ek = float(ek)  # mV
        self._ek_si = self.ek * 0.001
        if reversal_source not in ("nmodl_assigned", "nernst"):
            raise ValueError(
                f"reversal_source must be 'nmodl_assigned' or 'nernst'; "
                f"got {reversal_source!r}"
            )
        self.reversal_source = reversal_source
        self.nonspecific_carrier = nonspecific_carrier
        self.celsius = float(celsius)
        self.time_steps_ODE = int(time_steps_ODE)
        self._dt_ode_s = problem.dt.value / self.time_steps_ODE
        self._dt_ode_ms = self._dt_ode_s * 1e3  # NEURON wants ms

    def __str__(self):
        return "HhGenerated (generated from hh.mod)"

    def _init(self):
        """Allocate STATE Functions and run INITIAL block."""
        p = self.problem
        p._hh_m = dfx.fem.Function(p.V); p._hh_m.name = "hh_m"
        p._hh_h = dfx.fem.Function(p.V); p._hh_h.name = "hh_h"
        p._hh_n = dfx.fem.Function(p.V); p._hh_n.name = "hh_n"

        # Translated INITIAL block (scalar-evaluated at v_init).
        v = float(p.phi_m_init.value) * 1000.0  # V -> mV
        celsius = self.celsius
        rates_out = rates(v, celsius)
        hinf = rates_out['hinf']
        htau = rates_out['htau']
        minf = rates_out['minf']
        mtau = rates_out['mtau']
        ninf = rates_out['ninf']
        ntau = rates_out['ntau']
        m = minf
        h = hinf
        n = ninf
        p._hh_m.x.array[:] = float(m)
        p._hh_h.x.array[:] = float(h)
        p._hh_n.x.array[:] = float(n)

    def _eval(self, ion_idx):
        """Per-ion membrane channel current density (UFL, A/m²)."""
        p = self.problem
        ion = p.ion_list[ion_idx]
        name = ion['name']
        # cgx per-ion leak (zero out in problem config for exact NMODL semantics)
        g = ion['g_leak']
        # Reversal potentials. NEURON's hh.mod USEION blocks just say
        # "READ ena/ek" without binding them to concentrations; the
        # surrounding cell script supplies them. Default behaviour here
        # mirrors that: use the constant ena/ek passed at construction
        # time. The ``"nernst"`` mode falls through to cgx's
        # concentration-derived ``ion['E']``.
        E_na = self._ena_si if self.reversal_source == "nmodl_assigned" else ion['E']
        E_k = self._ek_si if self.reversal_source == "nmodl_assigned" else ion['E']
        if name == 'Na':
            g = g + self._gnabar_si * p._hh_m * p._hh_m * p._hh_m * p._hh_h
            return g * (p.phi_m_prev - E_na)
        if name == 'K':
            g = g + self._gkbar_si * p._hh_n * p._hh_n * p._hh_n * p._hh_n
            return g * (p.phi_m_prev - E_k)
        if name == self.nonspecific_carrier:
            return g * (p.phi_m_prev - ion['E']) + self._gl_si * (p.phi_m_prev - self._el_si)
        return self.zero

    def update_gating_variables(self):
        """Vectorized Rush-Larsen / forward-Euler substep using post-Sympy DERIVATIVE."""
        p = self.problem
        v = p.phi_m_prev.x.array * 1000.0  # V -> mV (NMODL convention)
        dt = self._dt_ode_ms
        celsius = self.celsius
        ek = getattr(p, '_ek', 0.0)
        ena = getattr(p, '_ena', 0.0)
        gkbar = self.gkbar
        gnabar = self.gnabar
        ik = getattr(p, '_ik', 0.0)
        ina = getattr(p, '_ina', 0.0)
        rates_out = rates(v, celsius)
        hinf = rates_out['hinf']
        htau = rates_out['htau']
        minf = rates_out['minf']
        mtau = rates_out['mtau']
        ninf = rates_out['ninf']
        ntau = rates_out['ntau']
        with p._hh_m.x.petsc_vec.localForm() as loc_m, p._hh_h.x.petsc_vec.localForm() as loc_h, p._hh_n.x.petsc_vec.localForm() as loc_n:
            for _ in range(self.time_steps_ODE):
                m = loc_m[:]
                h = loc_h[:]
                n = loc_n[:]
                m = minf-(-m+minf)*np.exp(-dt/mtau)
                h = hinf-(-h+hinf)*np.exp(-dt/htau)
                n = ninf-(-n+ninf)*np.exp(-dt/ntau)
                loc_m[:] = m
                loc_h[:] = h
                loc_n[:] = n
        gna = gnabar*m*m*m*h
        ina = gna*(v-ena); p._ina = ina
        gk = gkbar*n*n*n*n
        ik = gk*(v-ek); p._ik = ik
