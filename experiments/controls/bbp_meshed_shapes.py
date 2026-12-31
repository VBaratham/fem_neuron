"""NEURON on the shapes the FEM meshes: which BBP V_m differences are the
straightened sections? Needs `section_shapes.py bbp ...` first.
"""
from pathlib import Path as _P

ROOT = str(_P(__file__).resolve().parents[2]) + "/"
OUT = _P(__file__).resolve().parent / "_out"
OUT.mkdir(exist_ok=True)

import os,sys,pickle,numpy as np
os.chdir(ROOT + "comparisons/bbp_l5_ttpc1/cells")
import importlib.util
sp=importlib.util.spec_from_file_location("s",ROOT + "comparisons/bbp_l5_ttpc1/scenario.py"); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
from neuron import h
S=pickle.load(open(OUT / "spec_bbp.pkl","rb")); G={x.split(".")[-1]:(p,d) for x,p,d in zip(S["names"],S["pts"],S["d"])}
b=m.CELLS_DIR/"_shape_test.hoc"; b.write_text(m._wrapper_hoc()); h.load_file(b.name); b.unlink()
secs={s.name().split(".")[-1]:s for s in h.allsec()}
for k,s in secs.items():
    if k not in G or k.startswith(("soma","axon")): continue
    A=[seg.area() for seg in s]; At=sum(A); p,d=G[k]; gp=[seg.pas.g for seg in s]
    h.pt3dclear(sec=s)
    for q,w in zip(p,d): h.pt3dadd(*map(float,q),float(w),sec=s)
    B=sum(seg.area() for seg in s); f=At/B   # keep the section's membrane area, as the FEM does
    s.cm*=f
    for seg in s:
        seg.pas.g*=f
        for mech,par in(("Ih","gIhbar"),("NaTs2_t","gNaTs2_tbar"),("SKv3_1","gSKv3_1bar"),("Im","gImbar")):
            if h.ismembrane(mech,sec=s): o=getattr(seg,mech); setattr(o,par,getattr(o,par)*f)
names=list(secs); V=[h.Vector().record(secs[k](.5)._ref_v) for k in names]; h.dt=.025; h.finitialize(-71.2); h.continuerun(12); T=np.arange(len(V[0]))*.025
pk={k:np.array(v).max() for k,v in zip(names,V)}
z=ROOT + "comparisons/bbp_l5_ttpc1/trace_"; n,f=np.load(z+"neuron.npz"),np.load(z+"fem.npz"); N=[x.split(".")[-1] for x in n["site_names"]]
a=n["v_sites_mV"].max(1); c=f["v_sites_mV"].max(1); s=np.array([pk[k] for k in N])
v=np.array(V[names.index("soma[0]")]); print("RES soma pk %.1f@%.3f"%(v.max(),T[v.argmax()]),"axon0 %.1f"%pk["axon[0]"])
for k in("dend[71]","dend[72]","dend[70]","dend[6]","dend[5]","dend[95]","dend[105]","dend[59]","axon[0]","apic[114]"): i=N.index(k); print("RES %-9s NEURON %.1f  NEURON w/ meshed shapes %.1f  FEM %.1f"%(k,a[i],s[i],c[i]))
for g in("dend","apic"):
    i=[k for k,x in enumerate(N) if x.startswith(g)]; print("RES",g,"mean |FEM-NEURON| %.2f  mean |FEM-NEURON meshed shapes| %.2f; within5 %.0f%% -> %.0f%%"%(abs(c-a)[i].mean(),abs(c-s)[i].mean(),100*(abs(c-a)[i]<5).mean(),100*(abs(c-s)[i]<5).mean()))
