"""NEURON with its membrane spread along each section as the mesh spreads it.
Arg: 0 (as traced) or 1 (as meshed). Needs `section_shapes.py bbp ...` first.
"""
from pathlib import Path as _P

ROOT = str(_P(__file__).resolve().parents[2]) + "/"
OUT = _P(__file__).resolve().parent / "_out"
OUT.mkdir(exist_ok=True)

import os,sys,re,pickle,importlib.util,numpy as np
R=ROOT + "comparisons/"; os.chdir(R+"bbp_l5_ttpc1/cells"); on=sys.argv[1]
sp=importlib.util.spec_from_file_location("s",R+"bbp_l5_ttpc1/scenario.py"); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
from neuron import h
b=m.CELLS_DIR/f"_memb_{on}.hoc"; b.write_text(m._wrapper_hoc()); h.load_file(b.name); b.unlink()
S=list(h.allsec()); N=[s.name().split(".")[-1] for s in S]
Z=pickle.load(open(OUT / "spec_bbp.pkl","rb")); sh=[x.split(".")[-1] for x in Z["names"]]; cnt=0; keys=set()
def cum(p,d,u):
    p,d=np.asarray(p,float),np.asarray(d,float); L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]; x=np.linspace(0,L[-1],20001)
    k=np.r_[True,np.diff(L)>0]; dd=np.interp(x,L[k],d[k]); c=np.r_[0,np.cumsum((dd[1:]+dd[:-1])/2)]; return np.interp(u,x/L[-1],c/c[-1])
for s in S: s.nseg*=9
if on=="1":
    for s,n in zip(S,N):
        i=sh.index(n) if n in sh else -1
        if i<0 or Z["par"][i] is None or len(Z["pt3d"][i])<3: continue
        q=np.array(Z["pt3d"][i]); u=np.linspace(0,1,s.nseg+1)
        f=np.diff(cum(Z["pts"][i],Z["d"][i],u))/np.diff(cum(q[:,:3],q[:,3],u)); cnt+=1
        for seg,k in zip(s,f):
            seg.cm*=k
            for mech in seg:
                for p in mech:
                    if re.match(r"g.*bar",p.name()) or (mech.name()=="pas" and p.name().startswith("g")): p[0]*=k; keys.add(mech.name()+"."+p.name())
V=[h.Vector().record(s(.5)._ref_v) for s in S]; h.dt=.025; h.finitialize(-71.2); h.continuerun(12)
W=np.array([np.array(v) for v in V]); a=W.max(1); T=np.arange(W.shape[1])*.025
if on=="1": print("RES moved sections",cnt,"params",sorted(keys))
z=np.load(R+"bbp_l5_ttpc1/trace_fem.npz"); q=z["v_sites_mV"].max(1); d=abs(q-a); so=W[N.index("soma[0]")]
g=lambda r:[j for j,x in enumerate(N) if x.startswith(r)]
print("RES membrane as meshed" if on=="1" else "RES traced membrane","soma %.1f@%.3f"%(so.max(),T[so.argmax()]),"| FEM vs it: dend mean %.2f w2 %.0f%% w5 %.0f%%; apic mean %.2f"%(d[g("dend")].mean(),100*(d[g("dend")]<2).mean(),100*(d[g("dend")]<5).mean(),d[g("apic")].mean()))
print("   RES",[(n,round(float(a[N.index(n)]),1),round(float(q[N.index(n)]),1)) for n in("dend[71]","dend[72]","dend[57]","dend[32]","dend[63]","dend[69]","dend[70]","apic[4]","dend[105]")])
