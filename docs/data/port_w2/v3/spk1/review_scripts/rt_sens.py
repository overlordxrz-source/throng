import numpy as np
src=open('rt_surr.py').read().split("g=np.random.default_rng(0); RT")[0]
def go(nm,patch=None,**kw):
    s=src
    if patch: assert patch[0] in s; s=s.replace(*patch)
    ns={}; exec(s,ns); t=np.array([ns['run'](k,upd=450,**kw)[0] for k in range(8)])
    print(f"{nm:52s} nd@200 med {np.median(t[:,199]):.2f} max {t[:,199].max():.2f} | @300 {np.median(t[:,299]):.2f} [{t[:,299].min():.2f},{t[:,299].max():.2f}] | @400 {np.median(t[:,399]):.2f} [{t[:,399].min():.2f},{t[:,399].max():.2f}]",flush=True)
go("base")
go("noise half (sn 1.2, sa .5)",sn=1.2,sa=.5)
go("sim.py's rule: reach = .02+.935*q (most recent record)",patch=("return np.interp(q,Q,Rr)","return .02+.935*q"))
go("sim.py rule AND its binary low-noise reward",patch=("return np.interp(q,Q,Rr)","return .02+.935*q"),sn=.02,sa=.02)
