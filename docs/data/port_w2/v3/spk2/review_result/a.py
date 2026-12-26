import json,hashlib,numpy as np,glob,re
R="/Users/overlord/CascadeProjects/throng/docs/data/port_w2/v3/spk2/runs"
XY=np.array([(x,y) for x in range(-12,13) for y in range(-12,13)],float)
C=np.array([(x,y) for x in range(-12,13,4) for y in range(-12,13,4)],float)
E=np.exp(-((XY[:,None]-C[None])**2).sum(-1)/18.)
sh={l:json.load(open(f"{R}/score_{l}/tables_sha256.json")) for l in("s13","s11")}
def fwd(t,X):
    h=np.tanh(X@t[0]+t[1]); l=h@t[2]+t[3]; p=np.exp(l-l.max(1,keepdims=True)); return p/p.sum(1,keepdims=True)
ds=[4,6,8,12,7,10]; cell=np.array([[(int(round(d*np.cos(k*np.pi/4)))+12)*25+int(round(d*np.sin(k*np.pi/4)))+12 for d in ds] for k in range(8)])
sec=np.round(np.arctan2(XY[:,1],XY[:,0])/(np.pi/4)).astype(int)%8
print("sec==line",(sec[cell]==np.arange(8)[:,None]).all(), "angles",np.degrees(np.arctan2(XY[cell[:,3],1],XY[cell[:,3],0])).round(1))
print("held-out cell to nearest trained cell on its line",[[round(min(np.hypot(*(XY[cell[k,j]]-XY[cell[k,i]])) for i in range(4)),2) for j in(4,5)] for k in range(8)])
for n in [f"S13L{i}" for i in range(20,28)]+[f"S13N{i}" for i in range(30,38)]:
    f=f"{R}/{n}/{n}.npz"; H=hashlib.sha256(open(f,"rb").read()).hexdigest(); z=np.load(f,allow_pickle=True); t=[z[f"th{i}"] for i in range(4)]
    P=fwd(t,E); hist=list(z["hist"]); g=np.random.default_rng(int(n[4:])); 
    log=[json.loads(x[4:]) for x in open(f"{R}/{n}/{n}.log") if x.startswith("SPK {")]
    same=all(a["u"]==b["u"] and a["nd"]==b["nd"] and a["n"]==b["n"] for a,b in zip(log,hist))
    top=P[cell].argmax(-1); p_line=np.array([[P[cell[k,j],np.bincount(top[k,:4],minlength=8).argmax()] for j in range(6)] for k in range(8)])
    print(n,"sha",all(H==sh[l][n] for l in sh),"u",int(z["u"]),len(log),"hist=log",same,"dP %.1e"%abs(P-z["P_next"]).max(),"top/line",top[:,0].tolist() if (top==top[:,:1]).all() else "mixed","min P(word) trained %.3f held %.3f"%(p_line[:,:4].min(),p_line[:,4:].min()))
