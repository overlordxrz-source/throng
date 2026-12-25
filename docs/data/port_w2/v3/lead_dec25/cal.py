import sys,numpy as np; from sim import run
C=dict(wrong_dem=.03,wrong_nd=.02,q_snack=.1,reach_ok=.955,upd=400)      # calibrated so the fixed-code ceiling ~ S13's .937
J={"a":[("CEILING fixed code",dict(mode="perm")),("learn, demo=first 2 per word",{}),("learn, demo=first 16 bouts",dict(demo="count"))],
   "b":[("CONTROL deaf listener",dict(mode="deaf",demo="count")),("learn, demo=16, lr .02",dict(demo="count",lr=.02)),("learn, demo=16, weak listener .6",dict(demo="count",reach_ok=.6))]}
for n,k in J[sys.argv[1]]:
    r=[run(s,**{**C,**k}) for s in range(8)]; mi=[x["mi"] for x in r]; nd=[x["nd"] for x in r]
    print(f"{n:34s} MI med {np.median(mi):.2f} [{min(mi):.2f},{max(mi):.2f}] nd med {np.median(nd):.3f} [{min(nd):.3f},{max(nd):.3f}] words {sorted(x['words'] for x in r)} upd->2b {[x['upd_to_2bits'] for x in r]}",flush=True)
