"""GENERATED — do not edit manually.

Source:    /opt/anaconda3/envs/fem_neuron-env/lib/python3.11/site-packages/neuron/.data/share/modfile/hh.mod
Suffix:    hh
STATE:     m, h, n
Ions:      na, k
Generated: 2026-12-28 10:44:50 UTC

Re-generate with::

    python -m fem_neuron.compile_mods <dir-with-mod-files>
"""

from __future__ import annotations

import dolfinx as dfx
import numpy as np
import ufl

from CGx.KNPEMI.KNPEMIx_ionic_model import IonicModel
from fem_neuron._codegen.runtime import as_scalar, ion_init_value, ion_read, ion_write, owned_dofs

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

    def __init__(self, problem, *, tags=None, gnabar=0.12, gkbar=0.036, gl=0.0003, el=-54.3, ena=50.0, ek=-77.0, reversal_source="nmodl_assigned", nonspecific_carrier="Cl", celsius=6.3, time_steps_ODE=None):
        super().__init__(problem, tags)
        self.gnabar = float(gnabar)  # S/cm2
        self._gnabar_si = self.gnabar * 10000.0  # S/cm2 -> SI
        self.gkbar = float(gkbar)  # S/cm2
        self._gkbar_si = self.gkbar * 10000.0  # S/cm2 -> SI
        self.gl = float(gl)  # S/cm2
        self._gl_si = self.gl * 10000.0  # S/cm2 -> SI
        self.el = float(el)  # mV
        self._el_si = self.el * 0.001  # mV -> SI
        self.ena = float(ena)  # mV
        self._ena_si = self.ena * 0.001  # mV -> SI
        self.ek = float(ek)  # mV
        self._ek_si = self.ek * 0.001  # mV -> SI
        if reversal_source not in ("nmodl_assigned", "nernst"):
            raise ValueError(f"reversal_source must be 'nmodl_assigned' or 'nernst'; got {reversal_source!r}")
        self.reversal_source = reversal_source
        self.nonspecific_carrier = nonspecific_carrier
        self.celsius = float(celsius)
        if time_steps_ODE is None:
            from fem_neuron.config import config as _fc
            time_steps_ODE = _fc.solver.time_steps_ode
        self.time_steps_ODE = int(time_steps_ODE)
        self._dt_ode_s = problem.dt.value / self.time_steps_ODE
        self._dt_ode_ms = self._dt_ode_s * 1e3  # NEURON wants ms

    def __str__(self):
        return "HhGenerated (generated from hh.mod)"

    def _init(self):
        """Allocate STATE Functions and run INITIAL block."""
        p = self.problem
        self._dofs = owned_dofs(self, "hh")
        _ix = slice(None) if self._dofs is None else self._dofs
        if getattr(p, '_hh_m', None) is None:
            p._hh_m = dfx.fem.Function(p.V); p._hh_m.name = "hh_m"
        if getattr(p, '_hh_m_lhs', None) is None:
            p._hh_m_lhs = dfx.fem.Function(p.V); p._hh_m_lhs.name = "hh_m_lhs"
        if getattr(p, '_hh_h', None) is None:
            p._hh_h = dfx.fem.Function(p.V); p._hh_h.name = "hh_h"
        if getattr(p, '_hh_h_lhs', None) is None:
            p._hh_h_lhs = dfx.fem.Function(p.V); p._hh_h_lhs.name = "hh_h_lhs"
        if getattr(p, '_hh_n', None) is None:
            p._hh_n = dfx.fem.Function(p.V); p._hh_n.name = "hh_n"
        if getattr(p, '_hh_n_lhs', None) is None:
            p._hh_n_lhs = dfx.fem.Function(p.V); p._hh_n_lhs.name = "hh_n_lhs"

        m = 0.0
        h = 0.0
        n = 0.0
        # Translated INITIAL block (scalar-evaluated at v_init).
        v = float(p.phi_m_init.value) * 1000.0  # V -> mV
        celsius = self.celsius
        gnabar = self.gnabar
        gkbar = self.gkbar
        gl = self.gl
        el = self.el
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
        p._hh_m.x.array[_ix] = float(m)
        p._hh_h.x.array[_ix] = float(h)
        p._hh_n.x.array[_ix] = float(n)
        self.sync_lhs_state()

    def _eval(self, ion_idx):
        """Per-ion membrane channel current density (UFL, A/m²)."""
        p = self.problem
        ion = p.ion_list[ion_idx]
        name = ion['name']
        # cgx per-ion leak (zero out in problem config for exact NMODL semantics)
        g = ion['g_leak']
        I = None
        if name == 'Na':
            E = as_scalar('ena', getattr(p, '_ena', self.ena)) * 1e-3 if self.reversal_source == 'nmodl_assigned' else ion['E']
            I = (g + self._gnabar_si*p._hh_m*p._hh_m*p._hh_m*p._hh_h) * (p.phi_m_prev - E)
        if name == 'K':
            E = as_scalar('ek', getattr(p, '_ek', self.ek)) * 1e-3 if self.reversal_source == 'nmodl_assigned' else ion['E']
            I = (g + self._gkbar_si*p._hh_n*p._hh_n*p._hh_n*p._hh_n) * (p.phi_m_prev - E)
        if name == self.nonspecific_carrier:
            I = g * (p.phi_m_prev - ion['E']) if I is None else I
            I = I + (self._gl_si) * (p.phi_m_prev - self._el_si)
        return self.zero if I is None else I

    def _eval_g_for_ion(self, ion_idx):
        """V-gated conductance contribution to ion idx (UFL, S/m²)."""
        p = self.problem
        ion = p.ion_list[ion_idx]
        name = ion['name']
        G = None
        if name == 'Na':
            G = self._gnabar_si*p._hh_m_lhs*p._hh_m_lhs*p._hh_m_lhs*p._hh_h_lhs
        if name == 'K':
            G = self._gkbar_si*p._hh_n_lhs*p._hh_n_lhs*p._hh_n_lhs*p._hh_n_lhs
        if name == self.nonspecific_carrier:
            G = (self._gl_si) + (self.zero if G is None else G)
        return self.zero if G is None else G

    def sync_lhs_state(self):
        """Refresh the gate snapshot used by the implicit-conductance LHS term."""
        p = self.problem
        _ix = slice(None) if self._dofs is None else self._dofs
        p._hh_m_lhs.x.array[_ix] = p._hh_m.x.array[_ix]
        p._hh_h_lhs.x.array[_ix] = p._hh_h.x.array[_ix]
        p._hh_n_lhs.x.array[_ix] = p._hh_n.x.array[_ix]

    def update_gating_variables(self):
        """Vectorized Rush-Larsen / forward-Euler substep using post-Sympy DERIVATIVE."""
        p = self.problem
        _ix = slice(None) if self._dofs is None else self._dofs
        v = p.phi_m_prev.x.array[_ix] * 1000.0  # V -> mV (NMODL convention)
        dt = self._dt_ode_ms
        celsius = self.celsius
        ek = ion_read(p, 'ek', self._dofs)
        ena = ion_read(p, 'ena', self._dofs)
        gkbar = self.gkbar
        gnabar = self.gnabar
        ik = ion_read(p, 'ik', self._dofs)
        ina = ion_read(p, 'ina', self._dofs)
        rates_out = rates(v, celsius)
        hinf = rates_out['hinf']
        htau = rates_out['htau']
        minf = rates_out['minf']
        mtau = rates_out['mtau']
        ninf = rates_out['ninf']
        ntau = rates_out['ntau']
        with p._hh_m.x.petsc_vec.localForm() as loc_m, p._hh_h.x.petsc_vec.localForm() as loc_h, p._hh_n.x.petsc_vec.localForm() as loc_n:
            for _ in range(self.time_steps_ODE):
                m = loc_m[_ix]
                h = loc_h[_ix]
                n = loc_n[_ix]
                m = minf-(-m+minf)*np.exp(-dt/mtau)
                h = hinf-(-h+hinf)*np.exp(-dt/htau)
                n = ninf-(-n+ninf)*np.exp(-dt/ntau)
                loc_m[_ix] = m
                loc_h[_ix] = h
                loc_n[_ix] = n
        gna = gnabar*m*m*m*h
        ina = gna*(v-ena); ion_write(p, 'ina', self._dofs, ina)
        gk = gkbar*n*n*n*n
        ik = gk*(v-ek); ion_write(p, 'ik', self._dofs, ik)
