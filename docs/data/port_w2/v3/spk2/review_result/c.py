import json,numpy as np
exec(open("b.py").read().split("g=np.random")[0])
r={x["table"].split("/")[-1].replace(".npz",""):x for x in json.load(open("replay90.json"))["rows"]}
v={t:sum(x["by_world"]["hit"])/sum(x["by_world"]["n"]) for t,x in r.items()}; F=[t for t in v if t.startswith("rand")]
l=np.array([v[t] for t in L]);q=np.array([v[t] for t in F]);print(len(F),"unif %.3f perm0 %.3f learned %.3f fresh %.3f gap %+.3f p %.6f"%(v["unif"],v["perm:0"],l.mean(),q.mean(),l.mean()-q.mean(),exact(l,q)),l.round(3),q.round(3))
print("words fresh",[r[t]["w"]["words"] for t in F],"mean",np.mean([r[t]["w"]["words"] for t in F]))
A=lambda t,k:np.array(r[t]["by_world"][k],float);T=list(r);h=np.array([A(t,"hit") for t in T]);n=np.array([A(t,"n") for t in T]);li=[T.index(t) for t in L];qi=[T.index(t) for t in F];g=np.random.default_rng(0);o=[]
for _ in range(10000):
    w=g.integers(0,32,32);x=h[:,w].sum(1)/n[:,w].sum(1);o.append(x[g.choice(li,8)].mean()-x[g.choice(qi,len(qi))].mean())
print("CI worlds+seeds+codes",np.percentile(o,[2.5,97.5]).round(3))
