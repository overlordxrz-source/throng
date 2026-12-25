import numpy as np,os
B=os.path.expanduser('~/throng-backup/modal_b1/')
def go(f):
    z=np.load(B+f); g,a,inb,hear,st,pos,ate,dead,sec,dem,ip=[z[k] for k in('gen','a','inb','hear','start','pos','ate','dead','sec','dem','ipos')]
    W,T,N=g.shape; n=dict(bouts=0,meal=0,item=0,world=0,zero=0,zero_t0=0,wrongsec=0); 
    for w in range(W):
        for i in range(N):
            hs=np.flatnonzero(hear[w,:,i]); 
            for j,h in enumerate(hs):
                e=hs[j+1] if j+1<len(hs) else T
                seg=slice(h,e); m=inb[w,seg,i]; n['bouts']+=1
                gm=np.flatnonzero((g[w,seg,i]&m)); am=np.flatnonzero(ate[w,seg,i]&m)
                tg=gm[0] if len(gm) else 10**9; ta=am[0] if len(am) else 10**9; t=min(tg,ta)
                if t==10**9 or dead[w,h+t,i]: continue
                n['meal']+=1
                d=(pos[w,h+t,i].astype(int)-st[w,h+t,i]+48)%96-48
                assert a[w,h+t,i]==5
                if ta<=tg: n['item']+=1
                else:
                    n['world']+=1
                    if (d==0).all(): n['zero']+=1; n['zero_t0']+=t==0
                    else: n['wrongsec']+=int(np.round(np.arctan2(d[1],d[0])/(np.pi/4)))%8!=sec[w,h,i]
    print(f,n,'zero/meal %.4f zero/world %.3f'%(n['zero']/max(n['meal'],1),n['zero']/max(n['world'],1)))
for f in ['s20/s14/s14_%de7_traj_d%d_m0.npz'%(k,d) for k in(1,2,3) for d in(3,12)]+['f3k2/s13/s13_%de7_traj_d%d_m0.npz'%(k,d) for k in(1,3,10) for d in(3,12)]: go(f)
