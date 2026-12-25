import sys,numpy as np, sim
from sim import run
C=dict(wrong_dem=.03,wrong_nd=.02,q_snack=.1,reach_ok=.955,upd=400)
# k=0: the speaker's reward has no kin term -> gradient signal is zero except entropy. Implemented by lr on entropy only.
src=open('sim.py').read()
k0=src.replace("a=r-base;","a=0.*(r-base);"); assert k0!=src
ns0={"__name__":"k0"}; exec(k0,ns0)
rt=src.replace("th[np.arange(8),g.permutation(8)]=20.","th[np.arange(8),g.integers(0,8,8)]=20."); assert rt!=src
nsr={"__name__":"rt"}; exec(rt,nsr)
J={"k0":(ns0["run"],dict(demo="count"),8),"k0tok":(ns0["run"],{},8),"rand":(nsr["run"],dict(mode="perm",demo="count"),40),"randtok":(nsr["run"],dict(mode="perm"),40),"perm":(run,dict(mode="perm",demo="count"),8),"learn":(run,dict(demo="count"),8)}
f,k,n=J[sys.argv[1]]; r=[f(s,**{**C,**k}) for s in range(n)]
mi=[x["mi"] for x in r]; nd=[x["nd"] for x in r]; w=[x["words"] for x in r]
print(f"{sys.argv[1]:8s} n{n} MI {np.median(mi):.2f} [{min(mi):.2f},{max(mi):.2f}] nd med {np.median(nd):.3f} mean {np.mean(nd):.3f} [{min(nd):.3f},{max(nd):.3f}] p90 {np.percentile(nd,90):.3f} words mean {np.mean(w):.2f} {sorted(w)[-8:]}")
