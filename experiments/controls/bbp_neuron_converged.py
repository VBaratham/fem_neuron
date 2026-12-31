"""BBP in NEURON with finer segments and time step. Args: nseg factor, dt (ms),
label, e.g. `9 0.005 a`.
"""
from pathlib import Path as _P

ROOT = str(_P(__file__).resolve().parents[2]) + "/"
OUT = _P(__file__).resolve().parent / "_out"
OUT.mkdir(exist_ok=True)

import os,sys,importlib.util,numpy as np
R=ROOT + "comparisons/"; os.chdir(R+"bbp_l5_ttpc1/cells")
sp=importlib.util.spec_from_file_location("s",R+"bbp_l5_ttpc1/scenario.py"); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
from neuron import h
mult,dt,tag=int(sys.argv[1]),float(sys.argv[2]),sys.argv[3]
b=m.CELLS_DIR/f"_fine_{tag}.hoc"; b.write_text(m._wrapper_hoc()); h.load_file(b.name); b.unlink()
S=list(h.allsec())
for s in S: s.nseg*=mult
V=[h.Vector().record(s(.5)._ref_v) for s in S]; t=h.Vector().record(h._ref_t); h.steps_per_ms=1/dt; h.dt=dt; h.finitialize(-71.2); h.continuerun(12)
T=np.array(t); N=[s.name().split(".")[-1] for s in S]; W=np.array([np.array(v) for v in V]); a=W.max(1)
p=np.load(R+"bbp_l5_ttpc1/trace_fem.npz"); q=p["v_sites_mV"].max(1); assert [x.split(".")[-1] for x in p["site_names"]]==N
so=W[N.index("soma[0]")]; ax=W[N.index("axon[0]")]; d=abs(q-a); i=[j for j,x in enumerate(N) if x.startswith("dend")]; k=[j for j,x in enumerate(N) if x.startswith("apic")]
o=[f"RES nseg x{mult} dt {dt}: soma {so.max():.1f}@{T[so.argmax()]:.3f} axon0 {ax.max():.1f}@{T[ax.argmax()]:.3f} axon1 {a[N.index('axon[1]')]:.1f} | FEM vs this: dend mean {d[i].mean():.2f} within2 {100*(d[i]<2).mean():.0f}% within5 {100*(d[i]<5).mean():.0f}%, apic mean {d[k].mean():.2f}; worst "+str([(N[j],round(float(a[j]),1),round(float(q[j]),1)) for j in np.argsort(-d)[:6]])]
print(o[0])
if tag=="a": f=p["t_ms"]; print("RES FEM axon0 %.1f axon1 %.1f soma %.1f@%.3f"%(q[N.index("axon[0]")],q[N.index("axon[1]")],p["v_mV"].max(),f[p["v_mV"].argmax()]))
