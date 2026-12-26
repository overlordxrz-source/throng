import json,numpy as np,itertools,sys
exec(open("b.py").read().split("g=np.random")[0])
S1="/Users/overlord/CascadeProjects/throng/docs/data/port_w2/v3/spk1/b/runs"
adj=lambda i,j:(i-j)%8 in(1,7)
def pr(t): s=[adj(i,j) for i in range(8) for j in range(i) if t[i]==t[j]]; return sum(s),len(s)
def top(r):
    return [max(sorted(set(x)),key=x.count) if isinstance(x,list) else x for x in r["w"]["top"]]
rng=np.random.default_rng(2)
for l in("s13","s11"):
    D=[rd(l,f"k{k}") for k in(40,41,42,43)]
    v={t:sum(sum(d[t]["by_world"]["hit"]) for d in D)/sum(sum(d[t]["by_world"]["n"]) for d in D) for t in D[0]}; T={t:top(D[0][t]) for t in D[0]}
    if l=="s13":
        for nm,G in(("learned",L),("dealt",N),("random",Q)): a=[pr(T[t]) for t in G]; print(nm,"adjacent",sum(x[0] for x in a),"of",sum(x[1] for x in a)); 
        print("learned patterns",[T[t] for t in L])
        for nm,G in(("learned",L),("dealt",N)):   # speaker-level: permute directions within each speaker
            o=sum(pr(T[t])[0] for t in G); s=np.array([sum(pr(list(rng.permutation(T[t])))[0] for t in G) for _ in range(20000)]); print(nm,"perm test obs",o,"null mean %.2f"%s.mean(),"p %.5f"%((1+(s>=o).sum())/20001))
        aa=[t for t in Q if pr(T[t])[0]==pr(T[t])[1]]; print("random codes with all sharing adjacent",len(aa),[(t,len(set(T[t])),round(v[t],3)) for t in aa])
    F=lambda t,c:[[1,len(set(T[t])),*pr(T[t])][i] for i in c]
    for nm,c in(("words",[0,1]),("words+pairs",[0,1,2,3])):
        X=np.array([F(t,c) for t in Q],float);y=np.array([v[t] for t in Q]);XL=np.array([F(t,c) for t in L],float);yl=np.array([v[t] for t in L])
        b=np.linalg.lstsq(X,y,rcond=None)[0]; bs=[]
        for _ in range(5000):
            i=rng.integers(0,60,60);j=rng.integers(0,8,8);bb=np.linalg.lstsq(X[i],y[i],rcond=None)[0];bs.append((yl[j]-XL[j]@bb).mean())
        print(l,nm,"coef",b.round(3),"R2 %.3f"%(1-(y-X@b).var()/y.var()),"resid %+.3f CI"%(yl-XL@b).mean(),np.percentile(bs,[2.5,97.5]).round(3))
import glob,os
for f in sorted(glob.glob(S1+"/S1?[LN]?/*.npz")):
    z=np.load(f,allow_pickle=True); k="P_next" if "P_next" in z else "P"; P=z[k]; t=P.argmax(1).tolist() if P.shape[0]==8 else P.shape; print(os.path.basename(f),t,pr(t) if isinstance(t,list) else "")
