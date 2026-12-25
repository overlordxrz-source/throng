"""Toy of rung 2.1a: a learned speaker (softmax table token|sector, slow weights) calling to a listener that learns any
code within a life. The listener is NOT a network: it follows S13's measured behaviour (most recent ate=1 record of the
heard token; reach .928 if right). No reward names a call: the speaker gets only 'my young ate the item' (myopic, per bout).
ASSUMED, not measured: q_snack (world meal on a miss), one parent per young, memoryless speaker, reach on a wrong head = miss."""
import numpy as np, sys, json
def run(seed, mode="learn", demo="token", upd=1500, lives=128, B=29, lr=.05, ent=.01, wrong_dem=.329, wrong_nd=.10, q_snack=.2, reach_ok=.928, reach_dem=.92, reach_miss=.02, init=.01, trace=False):
    g=np.random.default_rng(seed); th=init*g.normal(size=(8,8)); m=v=np.zeros((8,8)); tr=[]
    if mode=="perm": th=np.full((8,8),-20.); th[np.arange(8),g.permutation(8)]=20.
    base=.5; ar=np.arange(lives)
    for u in range(upd if mode!="perm" else 20):
        p=np.exp(th-th.max(1,keepdims=True)); p/=p.sum(1,keepdims=True); cp=p.cumsum(1)
        mem=np.full((lives,8),-1); cnt=np.zeros((lives,8),int); G=np.zeros((8,8)); R=[];ND=[]
        for b in range(B):
            s=g.integers(0,8,lives); t=np.minimum((g.random((lives,1))>cp[s]).sum(1),7)
            dem=(cnt[ar,t]<2) if demo=="token" else np.full(lives,b<16) if demo=="count" else np.zeros(lives,bool); cnt[ar,t]+=1
            h=mem[ar,t]; h=np.where(h<0,g.integers(0,8,lives),h)
            if mode=="deaf": h=g.integers(0,8,lives)
            ok=h==s; pr=np.where(dem,reach_dem,np.where(ok,reach_ok,reach_miss)); r=(g.random(lives)<pr)
            wr=np.where(dem,wrong_dem,wrong_nd); snack=np.where(r,g.random(lives)<wr,g.random(lives)<q_snack); wrote=r|snack
            rec=np.where(snack,g.integers(0,8,lives),s); mem[ar,t]=np.where(wrote,rec,mem[ar,t])
            a=r-base; np.add.at(G,(s,t),a); gs=np.zeros(8); np.add.at(gs,s,a); G-=gs[:,None]*p
            R.append(r);ND.append(~dem)
        R=np.array(R);ND=np.array(ND); base=.9*base+.1*R.mean(); G/=lives*B
        lp=np.log(p+1e-12); H=-(p*lp).sum(1,keepdims=True); G+=ent*(-p*(lp+H))/8
        if mode!="perm":
            m=.9*m+.1*G; v=.999*v+.001*G*G; th=th+lr*(m/(1-.9**(u+1)))/(np.sqrt(v/(1-.999**(u+1)))+1e-8)
        pt=p.mean(0); mi=float((p*np.log2((p+1e-12)/(pt+1e-12))).sum(1).mean()); half=np.arange(B)>=B//2
        tr.append((mi,float(R[half][ND[half]].mean()) if ND[half].any() else np.nan))
    tr=np.array(tr); full=len(set(p.argmax(1)))
    hit=np.flatnonzero(tr[:,0]>=2.); 
    return dict(mi=round(tr[-20:,0].mean(),3),nd=round(np.nanmean(tr[-20:,1]),3),words=full,upd_to_2bits=int(hit[0]) if len(hit) else None)
if __name__=="__main__":
    S=range(12)
    for name,kw in [("CEILING fixed code",dict(mode="perm")),("CONTROL deaf listener",dict(mode="deaf")),("learn, demo=first 2 per word",{}),("learn, demo=first 16 bouts",dict(demo="count")),("learn, no demo at all",dict(demo="none")),("learn, bad records x2",dict(wrong_dem=.6,wrong_nd=.2,q_snack=.4)),("learn, entropy .003",dict(ent=.003))]:
        r=[run(s,**kw) for s in S]; mi=np.array([x["mi"] for x in r]); nd=np.array([x["nd"] for x in r])
        print(f"{name:32s} MI med {np.median(mi):.2f} [{mi.min():.2f},{mi.max():.2f}] nd reach med {np.median(nd):.3f} [{nd.min():.3f},{nd.max():.3f}] words {sorted(x['words'] for x in r)} upd->2bits {[x['upd_to_2bits'] for x in r]}",flush=True)
