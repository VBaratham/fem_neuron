"""Hay in NEURON with finer segments and time step. Args: nseg factor, dt (ms),
0|1 for Crank-Nicolson, e.g. `3 0.001 0`.
"""
from pathlib import Path as _P

ROOT = str(_P(__file__).resolve().parents[2]) + "/"
OUT = _P(__file__).resolve().parent / "_out"
OUT.mkdir(exist_ok=True)

import os,sys,importlib.util,numpy as np
R=ROOT + "comparisons/"; os.chdir(R+"hay2011/cells"); mult,dt=int(sys.argv[1]),float(sys.argv[2]); sec=sys.argv[3]=="1"
sp=importlib.util.spec_from_file_location("s",R+"hay2011/scenario.py"); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
from neuron import h
b=m.CELLS_DIR/f"_conv_{os.getpid()}.hoc"; b.write_text(m._wrapper_hoc()); h.load_file(b.name); b.unlink(); S=list(h.allsec()); N=[s.name().split(".")[-1] for s in S]
for s in S: s.nseg*=mult
V=[h.Vector().record(s(.5)._ref_v,.025) for s in S]
if sec: h.secondorder=2
h.steps_per_ms=1/dt; h.dt=dt; h.finitialize(-80); h.continuerun(12); W=np.array([np.array(v) for v in V]); a=W.max(1); T=np.arange(W.shape[1])*.025
z=np.load(R+"hay2011/trace_fem.npz"); f=z["v_sites_mV"]; q=f.max(1); d=abs(q-a); g=lambda r:[j for j,x in enumerate(N) if x.startswith(r)]; so=W[0]
print("RES x%d dt %g cn %d: soma %.1f@%.3f end %.2f (FEM %.2f)"%(mult,dt,sec,so.max(),T[so.argmax()],so[-1],f[0][-1]),"apic mean %.2f w2 %.0f w5 %.0f dend %.2f w2 %.0f w5 %.0f |"%(d[g("apic")].mean(),100*(d[g("apic")]<2).mean(),100*(d[g("apic")]<5).mean(),d[g("dend")].mean(),100*(d[g("dend")]<2).mean(),100*(d[g("dend")]<5).mean()),[(n,round(float(a[N.index(n)]),1),round(float(q[N.index(n)]),1)) for n in("apic[36]","apic[51]","apic[60]","apic[50]","apic[37]","apic[52]","dend[78]")])
