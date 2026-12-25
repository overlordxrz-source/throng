"""Tuning surrogate (free, before any real speaker run). Listener = MEASURED S13 response: non-led reach as a function of q = P(sector|word)
(blind planner's table, Dec 25). Reward in sd units: gain per hit g=.47 (measured, bout-count schedule), noise sd 1. Non-led bouts per 128
lives: 440 (random calls) to 1393 (one-to-one code), measured; linear in reach between. Usage: surr.py MULT LR ENT UPD [flat]"""
import numpy as np, sys
M,lr,ent,U=float(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]); flat=len(sys.argv)>5
Q=[0,.0375,.075,.125,.30,.475,.7375,1.]; RR=[.03,.03,.045,.052,.14,.234,.549,.86]
def run(seed):
    g=np.random.default_rng(seed); th=.01*g.normal(size=(8,8)); m=v=np.zeros((8,8)); tr=[]
    for u in range(U):
        p=np.exp(th-th.max(1,keepdims=True)); p/=p.sum(1,keepdims=True); q=p/p.sum(0,keepdims=True); R=np.interp(q,Q,RR) if not flat else np.full((8,8),.06)
        reach=(p*R).sum(1).mean(); n=int(M*(440+953*min(max((reach-.05)/.81,0),1)))
        s=g.integers(0,8,n); t=np.minimum((g.random((n,1))>p.cumsum(1)[s]).sum(1),7); r=.47*(g.random(n)<R[s,t])+g.normal(size=n)
        b=np.bincount(s,r,8)/np.maximum(np.bincount(s,minlength=8),1); a=r-b[s]; a/=a.std()
        G=np.zeros((8,8)); np.add.at(G,(s,t),a); gs=np.zeros(8); np.add.at(gs,s,a); G=(G-gs[:,None]*p)/n
        lp=np.log(p+1e-12); G+=ent*(-p*(lp-(p*lp).sum(1,keepdims=True)))/8
        m=.9*m+.1*G; v=.999*v+.001*G*G; th=th+lr*(m/(1-.9**(u+1)))/(np.sqrt(v/(1-.999**(u+1)))+1e-8); tr.append(reach)
    tr=np.array(tr); h=np.flatnonzero(tr>=.5); return tr[-1],(int(h[0]) if len(h) else None),len(set(p.argmax(1)))
X=[run(s) for s in range(8)]; print(f"lives x{M:g} lr {lr:g} ent {ent:g} upd {U}{' FLAT' if flat else ''}: final reach {sorted(round(float(x[0]),2) for x in X)} upd->.5 {[x[1] for x in X]} words {sorted(x[2] for x in X)}")
