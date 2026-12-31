"""Save the shapes the mesher gives each section (no meshing) to _out/, for the
other controls. Args: j7|hay|bbp h_outer grade_distance unused ecs_pad,
e.g. `bbp 800 2400 x 4000`.
"""
from pathlib import Path as _P

ROOT = str(_P(__file__).resolve().parents[2]) + "/"
OUT = _P(__file__).resolve().parent / "_out"
OUT.mkdir(exist_ok=True)

import os,sys,importlib.util,time,shutil
which,hout,grade,out=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),sys.argv[4]
os.environ["FEM_AXON_SHIFT_UM"]="11.3"
f={"j7":"ms_j7_diag","hay":"hay2011","bbp":"bbp_l5_ttpc1"}[which]
os.chdir(ROOT + 'comparisons/'+{'j7':'ms_j7','hay':'hay2011','bbp':'bbp_l5_ttpc1'}[which]+'/cells')
sp=importlib.util.spec_from_file_location("s",ROOT + f"comparisons/{f}/scenario.py"); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m); os.chdir(m.WORKING_DIR)
import fem_neuron._validation.cell_compare as cc, fem_neuron.mesh.branched as B
from fem_neuron import h
from fem_neuron.config import config
from pathlib import Path
import copy,numpy as np
c=copy.deepcopy(m.META["fem_config"]); c["mesh"]["h_outer_um"]=hout; c["mesh"]["grade_distance_um"]=grade; c["mesh"]["ecs_pad_um"]=float(sys.argv[5])
def fake(spec,stem,*a,**k):
    import pickle,inspect; fr=inspect.currentframe()
    while fr and "kept_sections" not in fr.f_locals: fr=fr.f_back
    ks=fr.f_locals["kept_sections"]; L=lambda s:(s.name() if callable(getattr(s,"name",None)) else str(getattr(s,"name",s)))
    pickle.dump(dict(names=[L(s) for s in ks],par=[None if s._parent_section is None else L(s._parent_section) for s in ks],pt3d=[[tuple(map(float,p)) for p in s._pt3d] for s in ks],pts=[np.array(s.points_um) for s in spec.sections],d=[np.array(s.diameters_um) for s in spec.sections]),open(OUT / ("spec_"+which+".pkl"),"wb")); print("RES",len(ks),len(spec.sections)); raise SystemExit
real=B.cylinder_branched_to_xdmf
B.cylinder_branched_to_xdmf=fake
if hasattr(cc,"cylinder_branched_to_xdmf"): cc.cylinder_branched_to_xdmf=fake
with config.override(c): m.run(h)
