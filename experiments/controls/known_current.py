"""How well does a cached mesh recover V_e of a known current? Uniform 1 A out of
the membrane, P1 Laplace on the ECS. Args: mesh key, probe z, zero|exact|mono
for the walls, e.g. `ec14970ed498436b 0 zero`.
"""
from pathlib import Path as _P

ROOT = str(_P(__file__).resolve().parents[2]) + "/"
OUT = _P(__file__).resolve().parent / "_out"
OUT.mkdir(exist_ok=True)

import sys,numpy as np,meshio
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import cg,LinearOperator
from scipy.spatial import cKDTree
key=sys.argv[1]; zc=float(sys.argv[2]) if len(sys.argv)>2 else 0
m=meshio.read(_P.home() / f".cache/fem_neuron/meshes/{key}.msh"); P=m.points
def get(ty):
    return np.vstack([c.data for c in m.cells if c.type==ty]),np.concatenate([d for c,d in zip(m.cells,m.cell_data["gmsh:physical"]) if c.type==ty])
T,tg=get("tetra"); F,fg=get("triangle"); T=T[tg==2]; mem=F[fg>=100]
print("RES",key,"box",P.min(0).round(0),P.max(0).round(0),"facet tags<100",np.unique(fg[fg<100]),"nverts",len(P),"ecs tets",len(T))
# P1 Laplace on ECS, sigma=1, outer nodes = 0
X=P[T]; D=np.stack([X[:,1]-X[:,0],X[:,2]-X[:,0],X[:,3]-X[:,0]],1); det=np.linalg.det(D); inv=np.linalg.inv(D); g=np.concatenate([-inv.sum(2,keepdims=True),inv],2) # (n,3,4)
K=np.einsum("nki,nkj->nij",g,g)*(abs(det)/6)[:,None,None]
n=len(P); A=coo_matrix((K.ravel(),(np.repeat(T,4,1).ravel(),np.tile(T,(1,4)).ravel())),shape=(n,n)).tocsr()
ar=.5*np.linalg.norm(np.cross(P[mem[:,1]]-P[mem[:,0]],P[mem[:,2]]-P[mem[:,0]]),axis=1); I=ar/ar.sum(); b=np.zeros(n); 
for k in range(3): np.add.at(b,mem[:,k],I/3)
used=np.zeros(n,bool); used[T]=True; lo,hi=P.min(0),P.max(0); wall=(np.abs(P-lo)<1e-3).any(1)|(np.abs(P-hi)<1e-3).any(1)
fr=np.where(used&~wall)[0]; AA=A[fr][:,fr]; d=1/AA.diagonal()
from scipy.sparse.linalg import spilu
try:
    import pyamg; M=pyamg.smoothed_aggregation_solver(AA).aspreconditioner()
except ImportError:
    M=LinearOperator(AA.shape,lambda x:d*x)
c=P[mem].mean(1); bc=sys.argv[3]
W=np.where(wall)[0]; u=np.zeros(n); q0=(c*I[:,None]).sum(0)
if bc=="exact": u[W]=[np.sum(I/(4*np.pi*np.linalg.norm(c-p,axis=1))) for p in P[W]]
if bc=="mono": u[W]=1/(4*np.pi*np.linalg.norm(P[W]-q0,axis=1))
x,info=cg(AA,(b-A@u)[fr],rtol=1e-8,maxiter=20000,M=M); u[fr]=x
c=P[mem].mean(1); R=np.geomspace(20,300 if n>60000 else 250,12)
from collections import OrderedDict
cen=P[T].mean(1); tree=cKDTree(cen)
out=[]
for r in R:
    p=np.array([r,0,zc]); val=np.nan; h=np.nan
    _,ids=tree.query(p,k=6000)
    for t in ids:
        l=g[t].T@(p-P[T[t,0]]); l[0]+=1
        if (l>-1e-9).all(): val=l@u[T[t]]; h=max(np.linalg.norm(P[T[t,i]]-P[T[t,j]]) for i in range(4) for j in range(i)); break
    ex=np.sum(I/(4*np.pi*np.linalg.norm(c-p,axis=1))); out.append((r,h,val,ex,val/ex))
o=np.array(out); print("RES",key,bc,"cg info",info,"\nRES r    ",o[:,0].round(0),"\nRES h    ",o[:,1].round(0),"\nRES ratio",o[:,4].round(2)); 
s=np.linalg.norm(P-P[mem].mean((0,1)),axis=1)
