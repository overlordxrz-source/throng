import numpy as np
O="/Users/overlord/throng-backup/scratch/review_dec25/"
for t in ["perm","m70","m40","m20","unif","merge2","one"]:
    d=dict(np.load(O+f"o_{t}.npz")); P=np.load(O+f"t_{t}.npy"); pi=np.load(O+"t_perm.npy").argmax(1) if t[0] in "pmu" and t!="merge2" else P.argmax(1)
    W,T,N=d["cl"].shape; B=[]
    for w in range(W):
        for n in range(N):
            last={}; openr=0.
            Rs=0.
            for s in range(T):
                Rs+=d["r"][w,s,n]
                if d["cl"][w,s,n]:
                    k,x=int(d["tok"][w,s,n]),int(d["sec"][w,s,n]); 
                    B.append((x,k,d["ate"][w,s,n],d["dem"][w,s,n],d["hung"][w,s,n],d["age"][w,s,n]>=1500,Rs)); Rs=0.
                if d["dead"][w,s,n]>0: Rs=0.
    B=np.array(B,float); sec,tok=B[:,0].astype(int),B[:,1].astype(int); ate,dem=B[:,2],B[:,3]>0; v3=(B[:,4]>0)&(B[:,5]>0)&~dem
    pref=tok==pi[sec]
    f=lambda m: f"{ate[m].mean():.3f}±{ate[m].std()/max(m.sum(),1)**.5:.3f}(n{m.sum()})" if m.any() else "-"
    print(f"{t:7s} v3nd {f(v3)} allreach {f(np.ones(len(ate),bool))} dem_share {dem.mean():.2f} | nd pref {f(~dem&pref)} nonpref {f(~dem&~pref)} | all pref {f(pref)} nonpref {f(~pref)} | return pref-nonpref {B[pref,6].mean()-(B[~pref,6].mean() if (~pref).any() else np.nan):+.3f}")
    if t=="merge2": print("   merged sectors nd",f(~dem&np.isin(sec,[0,1,6,7])),"clean",f(~dem&~np.isin(sec,[0,1,6,7])))
