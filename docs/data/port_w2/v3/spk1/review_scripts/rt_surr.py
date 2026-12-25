"""Red team surrogate of spk1.py's update (count-16 schedule): same optimiser lines, but nd-bout count, reward noise and S13's response to
partly consistent calls taken from measured files (rt_bouts.py; spk/e_unif.json 446 nd bouts, spk/e_perm.json 1393 per 32-world batch).
INFERRED, not a network run: response = interp in q=P(sector|token), measured under the per-word schedule."""
import numpy as np,sys
Q=[0,.0375,.075,.125,.30,.475,.7375,1.]; Rr=[.03,.03,.061,.052,.152,.234,.549,.869]
def Rof(P): q=P/np.maximum(P.sum(0,keepdims=True),1e-12); return np.interp(q,Q,Rr)
def run(seed,upd=600,mult=1,D=1.0,sa=1.0,sn=2.45,deaf=False,lr=.05,ent=.003):
    g=np.random.default_rng(seed); th=.01*g.normal(size=(8,8)); mo=v2=np.zeros((8,8)); tr=[]
    for u in range(upd):
        P=np.exp(th-th.max(1,keepdims=True)); P/=P.sum(1,keepdims=True); R=Rof(P); nd=(P*R).sum(1).mean(); tr.append(nd)
        n=int(mult*(446+(1393-446)*min(nd/.86,1))) if not deaf else mult*446
        s=g.integers(0,8,n); t=np.minimum((g.random((n,1))>P.cumsum(1)[s]).sum(1),7)
        hit=g.random(n)<(R[s,t] if not deaf else .06); r=np.where(hit,D+sa*g.normal(size=n),sn*g.normal(size=n))
        X=np.eye(8)[s]; adv=r-X@(X.T@r/np.maximum(X.sum(0),1)); adv/=adv.std()
        G=np.zeros((8,8)); np.add.at(G,(s,t),adv); gs=np.zeros(8); np.add.at(gs,s,adv); G=(G-gs[:,None]*P)/n
        lp=np.log(P+1e-12); H=-(P*lp).sum(1,keepdims=True); G=G+ent*(-P*(lp+H))/8
        mo=.9*mo+.1*G; v2=.999*v2+.001*G*G; th=th+lr*(mo/(1-.9**(u+1)))/(np.sqrt(v2/(1-.999**(u+1)))+1e-8)
    pt=P.mean(0); mi=(P*np.log2((P+1e-12)/(pt+1e-12))).sum(1).mean(); return np.array(tr),mi,len(set(P.argmax(1)))
g=np.random.default_rng(0); RT=np.array([ (np.eye(8)[g.integers(0,8,8)]*Rof(np.eye(8)[g.integers(0,8,8)])).sum(1).mean() for _ in range(1)])
T=[]
for _ in range(400):
    P=np.eye(8)[g.integers(0,8,8)]; T.append((P*Rof(P)).sum(1).mean())
print("random deterministic tables, this response: median %.3f p95 %.3f"%(np.median(T),np.percentile(T,95)))
for nm,kw in [("x1 batch (32 worlds)",{}),("x1, payoff .75",dict(D=.75)),("x1, payoff 1.2",dict(D=1.2)),("x4 batch",dict(mult=4)),("x1 lr .02",dict(lr=.02)),("DEAF training, table then read by hearing S13",dict(deaf=True))]:
    X=[run(s,**kw) for s in range(12)]; t=np.array([x[0] for x in X])
    print(f"{nm:46s} nd@200 med {np.median(t[:,199]):.2f} [{t[:,199].min():.2f},{t[:,199].max():.2f}] @400 {np.median(t[:,399]):.2f} [{t[:,399].min():.2f},{t[:,399].max():.2f}] @600 {np.median(t[:,-1]):.2f} [{t[:,-1].min():.2f},{t[:,-1].max():.2f}] | MI {np.median([x[1] for x in X]):.2f} words {sorted(x[2] for x in X)} | below random median @200: {(t[:,199]<np.median(T)).sum()}/12",flush=True)
