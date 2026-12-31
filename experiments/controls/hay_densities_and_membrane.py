"""Hay in NEURON with channel densities flattened per section and/or membrane
spread as meshed. Args: none|mean|mid, then 0|1, e.g. `mean 1`.
"""
from pathlib import Path as _P

ROOT = str(_P(__file__).resolve().parents[2]) + "/"
OUT = _P(__file__).resolve().parent / "_out"
OUT.mkdir(exist_ok=True)

import os,sys,re,pickle,importlib.util,numpy as np
R=ROOT + "comparisons/"; os.chdir(R+"hay2011/cells"); mode=sys.argv[1]
sp=importlib.util.spec_from_file_location("s",R+"hay2011/scenario.py"); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
from neuron import h
b=m.CELLS_DIR/f"_dens_{mode}.hoc"; b.write_text(m._wrapper_hoc()); h.load_file(b.name); b.unlink(); S=list(h.allsec()); N=[s.name().split(".")[-1] for s in S]
T0=re.compile(r"g.*bar"); var={}
for s,n in zip(S,N):
    segs=list(s); A=np.array([q.area() for q in segs])
    for mech in segs[0]:
        for p in mech:
            nm=p.name()
            if not T0.match(nm): continue
            v=np.array([getattr(q,nm) for q in segs])
            if np.ptp(v)>1e-3*abs(v).max(): var.setdefault(nm.split("_")[0],[]).append((n,round(float(v.max()/max(v.min(),1e-30)),1)))
            if mode=="mean": u=(v*A).sum()/A.sum()
            elif mode=="mid": u=getattr(s(.5),nm)
            else: continue
            for q in segs: setattr(q,nm,u)
for s in S: s.nseg*=9
def cum(p,d,u):
    L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]; x=np.linspace(0,L[-1],20001); k=np.r_[True,np.diff(L)>0]
    dd=np.interp(x,L[k],d[k]); c=np.r_[0,np.cumsum((dd[1:]+dd[:-1])/2)]; return np.interp(u,x/L[-1],c/c[-1])
if sys.argv[2]=="1":
    for s,n in zip(S,N):
        if n.startswith("soma") or s.n3d()<3: continue
        P=np.array([[s.x3d(i),s.y3d(i),s.z3d(i)] for i in range(s.n3d())]); D=np.array([s.diam3d(i) for i in range(s.n3d())]); u=np.linspace(0,1,s.nseg+1)
        f=np.diff(cum(P[[0,-1]],D[[0,-1]],u))/np.diff(cum(P,D,u))
        for q,k in zip(s,f):
            q.cm*=k
            for mech in q:
                for p in mech:
                    if T0.match(p.name()) or (mech.name()=="pas" and p.name().startswith("g")): p[0]*=k
V=[h.Vector().record(s(.5)._ref_v) for s in S]; h.dt=.025; h.finitialize(-80); h.continuerun(12); W=np.array([np.array(v) for v in V]); a=W.max(1)
z=np.load(R+"hay2011/trace_fem.npz"); q=z["v_sites_mV"].max(1); d=abs(q-a)
if mode=="none": print("RES varying:",{k:(len(v),sorted(v,key=lambda x:-x[1])[:3]) for k,v in var.items()})
g=lambda r:[j for j,x in enumerate(N) if x.startswith(r)]
print("RES",mode,"memb",sys.argv[2],"soma %.1f"%W[N.index("soma[0]")].max(),"end soma %.2f"%W[N.index("soma[0]")][-1],"| FEM vs it dend mean %.2f apic mean %.2f w2 %.0f w5 %.0f |"%(d[g("dend")].mean(),d[g("apic")].mean(),100*(d[g("apic")]<2).mean(),100*(d[g("apic")]<5).mean()),[(n,round(float(a[N.index(n)]),1),round(float(q[N.index(n)]),1)) for n in("apic[36]","apic[51]","apic[60]","apic[50]","apic[37]","apic[52]","dend[78]")])
