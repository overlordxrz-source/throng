import numpy as np
O="./"; pi=np.load(O+"t_perm.npy").argmax(1)
for t in ["perm","m70","m40","m20","unif"]:
    d=dict(np.load(O+f"o_{t}.npz")); W,T,N=d["cl"].shape; B=[]
    cs=np.concatenate([np.zeros((W,1,N)),d["r"].cumsum(1)],1)
    for w in range(W):
        for n in range(N):
            op=-1
            for s in range(T):
                if d["op"][w,s,n]: op=s
                if d["cl"][w,s,n] and op>=0:
                    k,x=d["tok"][w,s,n],d["sec"][w,s,n]; B.append((pi[x]==k,d["ate"][w,s,n],d["dem"][w,s,n],cs[w,s+1,n]-cs[w,op,n]))
                if d["dead"][w,s,n]>0: op=-1
    B=np.array(B,float); R=B[:,3]; pr=B[:,0]>0; at=B[:,1]>0; nd=B[:,2]==0
    d1=R[at].mean()-R[~at].mean(); snr=d1/R.std()
    out=f"{t:5s} bout return: ate {R[at].mean():+.2f} not {R[~at].mean():+.2f} sd all {R.std():.2f} sd within ate/not {R[at].std():.2f}/{R[~at].std():.2f}"
    if (~pr).any():
        for nm,m in (("all",nd|~nd),("nd",nd)):
            a,b=R[m&pr],R[m&~pr]; out+=f" | {nm} pref-nonpref {a.mean()-b.mean():+.3f} se {(a.var()/len(a)+b.var()/len(b))**.5:.3f}"
    print(out)
