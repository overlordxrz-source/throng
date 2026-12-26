import json,numpy as np
from math import comb
R="/Users/overlord/CascadeProjects/throng/docs/data/port_w2/v3/spk2/runs"
def rd(l,f):
    o={}
    for r in json.load(open(f"{R}/score_{l}/{f}.json"))["rows"]:
        t=r["table"]; pre=t.split(":")[0]+":" if ":" in t and "/" in t else ""; o[pre+t.split("/")[-1].replace(".npz","")]=r
    return o
L=[f"S13L{i}" for i in range(20,28)];N=[f"S13N{i}" for i in range(30,38)];Q=[f"rand:{i}" for i in range(60)]
def exact(a,b):  # exact rank-sum by DP over doubled midranks, conditional on ties
    x=np.r_[a,b]; r2=np.array([int(2*(x<v).sum()+(x==v).sum()+1) for v in x]); k=len(a); o=r2[:k].sum(); M=int(np.sort(r2)[-k:].sum())
    W=[[0]*(M+1) for _ in range(k+1)]; W[0][0]=1
    for r in r2:
        for j in range(k-1,-1,-1):
            src=W[j]; dst=W[j+1]
            for s in range(M-r,-1,-1):
                if src[s]: dst[s+r]+=src[s]
    return sum(W[k][o:])/comb(len(x),k)
def rep(tag,v):
    l,n,q=[np.array([v[t] for t in S]) for S in(L,N,Q)]
    print(tag,"learned %.3f [%.3f %.3f] dealt %.3f rand %.3f gap %+.3f unif %.3f perm %.3f p95 %.3f >p95 %d >=.9bar %d | p1 %.6f p2 %.7f AUC %.3f"%(l.mean(),l.min(),l.max(),n.mean(),q.mean(),l.mean()-q.mean(),v["unif"],np.mean([v[f"perm:{i}"] for i in range(3)]),np.percentile(q,95),(l>np.percentile(q,95)).sum(),(l>=.9*np.mean([v[f"perm:{i}"] for i in range(3)])).sum(),exact(l,n),exact(l,q),(l[:,None]>q).mean()))
g=np.random.default_rng(1)
for l in("s13","s11"):
    D=[rd(l,f"k{k}") for k in(40,41,42,43)]; T=list(D[0]); h=np.array([sum([d[t]["by_world"]["hit"] for d in D],[]) for t in T],float); n=np.array([sum([d[t]["by_world"]["n"] for d in D],[]) for t in T],float)
    ix={t:i for i,t in enumerate(T)}; li,ni,qi=[np.array([ix[t] for t in S]) for S in(L,N,Q)]
    rep(l+" pooled   ",dict(zip(T,h.sum(1)/n.sum(1))))
    for k in range(4): s=slice(32*k,32*k+32); rep(f"{l} k4{k}      ",dict(zip(T,h[:,s].sum(1)/n[:,s].sum(1))))
    rep(l+" hits/world",dict(zip(T,h.mean(1)))); rep(l+" mean world rate",dict(zip(T,np.nanmean(np.where(n>0,h/np.maximum(n,1),np.nan),1))))
    food=np.array([sum([d[t]["by_world"]["food"] for d in D],[]) for t in T]); rep(l+" food/world",dict(zip(T,food.mean(1))))
    print("  mean n per table learned %.0f dealt %.0f rand %.0f"%tuple(n[i].sum(1).mean() for i in(li,ni,qi)))
    a,b,c=[],[],[]
    for _ in range(10000):
        w=g.integers(0,128,128); v=h[:,w].sum(1)/n[:,w].sum(1); a.append(v[li].mean()-v[qi].mean()); l2,q2=g.choice(li,8),g.choice(qi,60); b.append(v[l2].mean()-v[q2].mean()); c.append(v[li].mean()-v[ni].mean())
    print("  gap CI95: worlds only",np.percentile(a,[2.5,97.5]).round(3),"worlds+seeds+codes",np.percentile(b,[2.5,97.5]).round(3),"min",round(min(b),3),"learned-dealt worlds",np.percentile(c,[2.5,97.5]).round(3))
    v=h.sum(1)/n.sum(1); W={t:D[0][t]["w"]["words"] for t in T}
    for k in(4,5,6,7,8): print("  words",k,"random",len(x:=[v[ix[t]] for t in Q if W[t]==k]),np.round(np.mean(x),3) if x else "","learned",[round(v[ix[t]],3) for t in L if W[t]==k])
    q=[t for t in Q if 5<=W[t]<=7]; print("  word-count-weighted gap: %+.3f"%np.mean([v[ix[t]]-np.mean([v[ix[s]] for s in Q if W[s]==W[t]]) for t in L]))
def held(ks,ds=("7","10")):
    o={}
    D=[rd("s13",k) for k in ks]
    for t in D[0]: H=np.array([d[t]["by_d"].get(x,[0,0]) for d in D for x in ds]).sum(0); o[t]=H[0]/H[1]
    return o,D
o,D=held(["held44","held45"]); rep("new d 7+10 ",o)
for k in("held44","held45"): rep("new d "+k,held([k])[0])
for d in("7","10"): rep("new d="+d,held(["held44","held45"],(d,))[0])
print("n at 7,10 pooled per learned table",[sum(x[t]["by_d"][d][1] for x in D for d in("7","10")) for t in L])
s=rd("s13","sight40");k=rd("s13","k40")
for x in("swap","nodir","nodist"): print(x,np.mean([s[f"{x}:{t}"]["nd"] for t in L]).round(4),sum(k[t]["nd"]>s[f"{x}:{t}"]["nd"] for t in L),"ties",sum(k[t]["nd"]==s[f"{x}:{t}"]["nd"] for t in L))
print("swap vs nodir nd",[(round(s["swap:"+t]["nd"],3),round(s["nodir:"+t]["nd"],3)) for t in L]); print("true k40",np.mean([k[t]["nd"] for t in L]))
t4=[rd("s13",f"top4{i}") for i in(0,1)];sh=rd("s13","shuffled40")
P=lambda D,t:sum(sum(d[t]["by_world"]["hit"]) for d in D)/sum(sum(d[t]["by_world"]["n"]) for d in D)
print("top learned %.3f dealt %.3f"%tuple(np.mean([P(t4,"top:"+t) for t in S]) for S in(L,N)),"shuffled",np.mean([sh[t]["nd"] for t in L]).round(3),np.mean([sh[t]["nd"] for t in N]).round(3))
