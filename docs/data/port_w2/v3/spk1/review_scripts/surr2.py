"""Speaker REINFORCE against a listener whose reach is the MEASURED S13 response (o_*.npz): nd reach as a function of
q = P(sector | token) under the speaker's table; demonstrated bouts reach .92 whatever the call. 128 lives x 27 bouts per update."""
import numpy as np,sys
D,SA,SN=map(float,sys.argv[1:4])
RT=lambda g,e: np.where(e,D+SA*g.normal(size=e.shape),SN*g.normal(size=e.shape))
Q=[0,.0375,.075,.125,.30,.475,.7375,1.]; Rr=[.03,.03,.061,.052,.152,.234,.549,.869]
def run(seed,demo="token",flat=False,upd=600,lr=.05,ent=.003,L=128,B=27,nd_only=False):
    g=np.random.default_rng(seed); th=.01*g.normal(size=(8,8)); m=v=np.zeros((8,8)); base=np.full(8,.6*D); hit=None
    for u in range(upd):
        p=np.exp(th-th.max(1,keepdims=True)); p/=p.sum(1,keepdims=True); q=p/p.sum(0,keepdims=True); R=np.interp(q,Q,Rr)
        if flat: R=np.full((8,8),.08)
        s=g.integers(0,8,(L,B)); t=np.minimum((g.random((L,B,1))>p.cumsum(1)[s]).sum(-1),7)
        oh=np.eye(8)[t]; idx=(oh.cumsum(1)*oh).sum(-1); dem=idx<=2 if demo=="token" else np.arange(B)[None]<14
        r=RT(g,(g.random((L,B))<np.where(dem,.92,R[s,t]))); w=(~dem if nd_only else np.ones_like(dem)).astype(float)
        a=(r-base[s])*w; G=np.zeros((8,8)); np.add.at(G,(s,t),a); gs=np.zeros(8); np.add.at(gs,s,a); G-=gs[:,None]*p; G/=max(w.sum(),1)
        for k in range(8):
            z=(s==k)&(w>0); base[k]=.9*base[k]+.1*r[z].mean() if z.any() else base[k]
        lp=np.log(p+1e-12); G+=ent*(-p*(lp-(p*lp).sum(1,keepdims=True)))/8
        m=.9*m+.1*G; v=.999*v+.001*G*G; th=th+lr*(m/(1-.9**(u+1)))/(np.sqrt(v/(1-.999**(u+1)))+1e-8)
        pt=p.mean(0); mi=(p*np.log2((p+1e-12)/(pt+1e-12))).sum(1).mean()
        if mi>=2 and hit is None: hit=u
        if u==199: m200=mi
    return mi,m200,hit,(p*R).sum(1).mean()
for nm,kw in [("homeostatic, lr .05",{}),("homeostatic, lr .02",dict(lr=.02,upd=1000)),("CONTROL ignores word, lr .02",dict(lr=.02,upd=1000,flat=True))]:
    X=[run(s,**kw) for s in range(6)]
    print(f"{nm:32s} final MI {[round(x[0],2) for x in X]} MI@200 {[round(x[1],2) for x in X]} nd reach {[round(x[3],2) for x in X]} upd->2bits {[x[2] for x in X]}",flush=True)
