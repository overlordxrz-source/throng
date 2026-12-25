import numpy as np
# red team: per-bout own-drive return, energy at call rebuilt from the telescoping reward r=20*(drive(E0)-drive(E1)), drive=(.8-E)^2, birth E=.6
pi=np.load('t_perm.npy').argmax(1)
for t in ["perm","m70","m40","m20","unif"]:
    d=dict(np.load(f"o_{t}.npz")); W,T,N=d["cl"].shape; B=[]
    for w in range(W):
        for n in range(N):
            cum=0.;op=0;co=0.;bi=1
            r=d["r"][w,:,n]
            for s in range(T):
                if d["op"][w,s,n]: co=cum
                cum+=r[s]
                if d["cl"][w,s,n]:
                    x,k=int(d["sec"][w,s,n]),int(d["tok"][w,s,n])
                    es=.8-np.sqrt(max(.04-co/20,0)); B.append((x,k,d["ate"][w,s,n],d["dem"][w,s,n]>0,es,bi,cum-co,d["dead"][w,s,n]>0)); bi+=1
                if d["dead"][w,s,n]>0: cum=0.;co=0.;bi=1
    B=np.array(B,float); s=B[:,0].astype(int); pref=(B[:,1]==pi[s]); ate=B[:,2]>0; dem=B[:,3]>0
    R=B[:,6]; es=B[:,4]; X=np.concatenate([np.eye(8)[s],es[:,None],es[:,None]**2,B[:,5:6]/30],1)
    q=~dem; b16=B[:,5]>16
    out=[f"{t:5s} bouts {len(B)} nd {q.sum()} bouts>16th {b16.sum()}"]
    for nm,m in(("nd",q),):
        a=R[m]-X[m]@np.linalg.lstsq(X[m],R[m],rcond=None)[0]; e=ate[m]
        out.append(f"{nm}: raw sd {R[m].std():.2f} resid sd {a.std():.2f} ate-not raw {R[m][e].mean()-R[m][~e].mean():+.2f} resid {a[e].mean()-a[~e].mean():+.2f} sd ate/not {a[e].std():.2f}/{a[~e].std():.2f}")
        p=pref[m]
        if (~p).any(): out.append(f"reach pref {e[p].mean():.3f} (n{p.sum()}) non {e[~p].mean():.3f}; resid pref-non {a[p].mean()-a[~p].mean():+.3f} se {(a[p].var()/p.sum()+a[~p].var()/(~p).sum())**.5:.3f}")
    print(" | ".join(out))
