# discriminating check: listener with NO direction geometry (surr2 curve). sight = blurred eye v one-hot place (no smoothness). Count neighbour sharing.
import numpy as np,sys
exec(open("/Users/overlord/CascadeProjects/throng/docs/data/port_w2/v3/spk2/net.py").read())
GAIN=float(sys.argv[2]);kind=sys.argv[1];S=int(sys.argv[3]);null=int(sys.argv[4]);lr,ent,U=.03,.03,600
Qx=[0,.0375,.075,.125,.30,.475,.7375,1.];RR=[.03,.03,.045,.052,.14,.234,.549,.86]
TR=np.array([[(round(d*np.cos(k*np.pi/4))+12)*25+round(d*np.sin(k*np.pi/4))+12 for d in (4,6,8,12)] for k in range(8)])
X0=EYE.copy()
if kind=="shuf":   # same eye pictures, but whole lines relabelled to random other lines is trivial; instead break geometry: line-indicator features, equal overlap between every two lines
    X0=np.zeros_like(EYE)
    for k in range(8): X0[TR[k],k*6:k*6+6]=1.2
adj=lambda i,j:(i-j)%8 in(1,7)
A=B=0;w=[];rr=[]
for seed in range(S):
    g=np.random.default_rng(1000+seed);th=net_init(g);mo=[0*t for t in th];v2=[0*t for t in th]
    for u in range(U):
        P,h=net_fwd(th,X0);p=P[TR].mean(1);q=p/p.sum(0,keepdims=True);R0=np.interp(q,Qx,RR);r0=(p*R0).sum(1).mean();n=int(440+953*min(max((r0-.05)/.81,0),1))
        s=g.integers(0,8,n);c=TR[s,g.integers(0,4,n)];t=np.minimum((g.random((n,1))>P[c].cumsum(1)).sum(1),7)
        a,_=center(GAIN*(g.random(n)<R0[s,t])+g.normal(size=n),c,[g.random(n)])
        if null:a=deal(a,c,[77,seed,u])
        _,D=dlogits(P,c,t,a,ent);th,mo,v2=adam(th,mo,v2,net_grad(th,X0,D,h),u,lr)
    P,_=net_fwd(th,X0);t=P[TR].mean(1).argmax(1);w.append(len(set(t.tolist())));rr.append(r0);z=[adj(i,j) for i in range(8) for j in range(i) if t[i]==t[j]];A+=sum(z);B+=len(z)
print(f"{kind} gain {GAIN} null {null}: adjacent {A} of {B} = {A/max(B,1):.2f} (chance .286); words {np.bincount(w,minlength=9).tolist()} mean {np.mean(w):.2f}; reach {np.mean(rr):.3f}",flush=True)
