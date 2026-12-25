"""Fakes only: a good set, a no-effect set (must FAIL), and broken sets (must be refused)."""
import hashlib, json, os, subprocess, sys, tempfile
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
def make(R, eff=.25, cut=None, badnull=None, swap=None, wronglist=False):
    g = np.random.default_rng(0)
    for li in ("s13", "s11"):
        os.makedirs(f"{R}/score_{li}"); sha = {}; q = {"unif": .1, "perm:0": .85, "perm:1": .85, "perm:2": .85, **{f"rand:{i}": .3 + .007 * i for i in range(60)}}
        for k in "LN":
            for s in range(4, 9):
                n = f"{li.upper()}{k}{s}"; os.makedirs(f"{R}/{n}"); u = 595 if n == cut else 600; f = f"{R}/{n}/{n}.npz"
                np.savez(f, u=u, hist=np.array([dict(u=i) for i in range(u)], dtype=object), P_next=g.random((8, 8))); sha[n] = hashlib.sha256(open(f, "rb").read()).hexdigest() if n != swap else "x"
                json.dump(dict(seed=s, listener=li, null=int(k == "N") if n != badnull else 1 - int(k == "N"), trainer="bca83cdf"), open(f"{R}/{n}/provenance.json", "w")); q[f"/v/{n}.npz"] = .5 + .01 * ((s * 3) % 5) + (eff if k == "L" else .002)
        json.dump(sha, open(f"{R}/score_{li}/tables_sha256.json", "w"))
        for ks in (10, 11, 12, 13):
            json.dump(dict(cfg=dict(spk_seed=ks, init_params=f"/m/seeds/{'s13' if wronglist else li}/{'s13' if wronglist else li}_10e7.params"), rows=[dict(table=t, mode=0, by_world=dict(hit=(g.random((32, 15)) < v).sum(1).tolist() if False else [round(15 * v * 1000) / 1000] * 32, n=[15] * 32)) for t, v in q.items()]), open(f"{R}/score_{li}/k{ks}.json", "w"))
        json.dump(dict(rows=[dict(table=t, nd=.1) for t in q if t.startswith("/v/")]), open(f"{R}/score_{li}/shuffled.json", "w"))
for label, kw in (("good", {}), ("no effect", dict(eff=0.)), ("cut short", dict(cut="S11L6")), ("arm swapped", dict(badnull="S13N4")), ("altered table", dict(swap="S13L5")), ("wrong listener", dict(wronglist=True))):
    with tempfile.TemporaryDirectory() as R:
        make(R, **kw); r = subprocess.run([sys.executable, f"{H}/score_b.py", R], capture_output=True, text=True)
        print(f"{label:15s} exit {r.returncode} |", (r.stdout if r.returncode == 0 else r.stderr).strip().splitlines()[-1]); P = [x for x in r.stdout.splitlines() if x.startswith("PRIMARY")]; print("   ", P[0] if P and r.returncode == 0 else "")
