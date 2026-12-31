"""Hay in NEURON with a fixed calcium reversal, as the FEM has.
Arg: dyn, fix, fix<mV> or dt (5x smaller time step).
"""
from pathlib import Path as _P

ROOT = str(_P(__file__).resolve().parents[2]) + "/"
OUT = _P(__file__).resolve().parent / "_out"
OUT.mkdir(exist_ok=True)

import os,sys,importlib.util,numpy as np
R=ROOT + "comparisons/"; os.chdir(R+"hay2011/cells"); mode=sys.argv[1]
sp=importlib.util.spec_from_file_location("s",R+"hay2011/scenario.py"); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
from neuron import h
b=m.CELLS_DIR/f"_eca_{mode}.hoc"; b.write_text(m._wrapper_hoc()); h.load_file(b.name); b.unlink(); S=list(h.allsec()); N=[s.name().split(".")[-1] for s in S]
ca=[s for s in S if h.ismembrane("ca_ion",sec=s)]
A=S[N.index("apic[36]")]; so=S[0]; rec={k:h.Vector().record(getattr(x(.5),"_ref_"+k)) for k,x in(("eca",A),)}; cs=h.Vector().record(so(.5)._ref_eca); cai=h.Vector().record(A(.5)._ref_cai)
V=[h.Vector().record(s(.5)._ref_v) for s in S]; h.dt=.025 if mode!="dt" else .005
st=int(h.ion_style("ca_ion",sec=A))
h.finitialize(-80); e0=A(.5).eca
if mode.startswith("fix"):
    E=e0 if mode=="fix" else float(mode[3:])
    for s in ca:
        h.ion_style("ca_ion",3,1,0,0,0,sec=s)
        for q in s: q.eca=E
    h.fcurrent()
if mode=="dt": h.steps_per_ms=200
h.continuerun(12); W=np.array([np.array(v) for v in V]); a=W.max(1); T=np.arange(W.shape[1])*h.dt
z=np.load(R+"hay2011/trace_fem.npz"); f=z["v_sites_mV"]; q=f.max(1); d=abs(q-a); g=lambda r:[j for j,x in enumerate(N) if x.startswith(r)]
E=np.array(rec["eca"])
print("RES",mode,"style",st,"eca0 %.1f"%e0,"apic36 eca min/end %.1f/%.1f soma eca min %.1f cai max %.2e"%(E.min(),E[-1],np.array(cs).min(),np.array(cai).max()),"| end V soma %.2f (FEM %.2f)"%(W[0][-1],f[0][-1]),"apic mean %.2f w2 %.0f w5 %.0f dend %.2f |"%(d[g("apic")].mean(),100*(d[g("apic")]<2).mean(),100*(d[g("apic")]<5).mean(),d[g("dend")].mean()),[(n,round(float(a[N.index(n)]),1),round(float(q[N.index(n)]),1)) for n in("apic[36]","apic[51]","apic[60]","apic[50]","apic[37]","dend[78]")])
