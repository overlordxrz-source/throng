"""Fakes only: a good set, sets that must fail for one stated reason, and broken sets that must be refused."""
import concurrent.futures as cf, hashlib, json, os, re, subprocess, sys, tempfile
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); src = open(f"{H}/score2.py").read(); T = re.search(r'TRAINER = "(\w+)"', src).group(1); LI = dict(re.findall(r'(s1[13])="(\w{64})"', src))
def make(R, only_new=0., eff=.25, base=.5, held=None, sight=.4, cut=None, arm=None, swap=None, keys=0, trainer=T):
    rng = np.random.default_rng(0); N = [f"S13L{s}" for s in range(20, 28)] + [f"S13N{s}" for s in range(30, 38)]; w = dict(words=7, same=8, mi=2., top=[[i, i, i, i] for i in range(8)]); wh = dict(w, top=[[i, i] for i in range(8)]); sha = {}
    for n in N:
        os.makedirs(f"{R}/{n}"); u = 595 if n == cut else 600; f = f"{R}/{n}/{n}.npz"; np.savez(f, u=u, hist=np.array([dict(u=i) for i in range(u)], dtype=object), P_next=rng.random((625, 8))); sha[n] = "x" if n == swap else hashlib.sha256(open(f, "rb").read()).hexdigest()
        json.dump(dict(seed=int(n[4:]), listener="s13", null=int(n[3] == "N") ^ (n == arm), trainer=trainer, dset="4,6,8,12", listener_sha=LI["s13"]), open(f"{R}/{n}/provenance.json", "w"))
    v = lambda n, e: base - .2 * (n[3] == "N") + .01 * (int(n[4:]) * 3 % 8) + (e if n[3] == "L" else 0)  # noqa: E731
    ref = {"unif": .1, **{f"perm:{i}": .85 for i in range(3)}, **{f"rand:{i}": .35 + .005 * i for i in range(60)}}; row = lambda t, x, m=0, w_=w, dn=0.: dict(table=t, mode=m, w=w_, by_world=dict(hit=[100 * x] * 32, n=[100] * 32), by_d={"4": [900., 1000], "7": [1000 * (x - dn), 1000], "10": [1000 * (x - dn), 1000]})  # noqa: E731
    for li in LI:
        os.makedirs(f"{R}/score_{li}"); json.dump(sha, open(f"{R}/score_{li}/tables_sha256.json", "w")); json.dump(dict(trainer=T, listener_sha=LI[li]), open(f"{R}/score_{li}/provenance.json", "w"))
        def put(nm, rows, ds="4,6,8,12"): json.dump(dict(cfg=dict(spk_seed=int(nm[-2:]) + keys, dset=ds, ang=0, audit=0, init_params=f"/m/{li}/{li}_10e7.params"), rows=rows), open(f"{R}/score_{li}/{nm}.json", "w"))
        for ks in range(40, 44): put(f"k{ks}", [row(t, x) for t, x in ref.items()] + [row(f"/v/{n}.npz", v(n, eff)) for n in N])
        for ks in (44, 45): put(f"held{ks}", [row(t, x, 0, wh) for t, x in ref.items()] + [row(f"/v/{n}.npz", v(n, eff if held is None else held), 0, wh, only_new) for n in N], "4,6,8,12,4,6,8,12,7,10")
        for ks in (40, 41): put(f"top{ks}", [row(f"top:/v/{n}.npz", v(n, eff)) for n in N])
        put("sight40", [row(f"{k}:/v/{n}.npz", v(n, eff) - (sight if k != "nodist" else 0)) for k in ("swap", "nodir", "nodist") for n in N]); put("shuffled40", [row(f"/v/{n}.npz", .1, 3) for n in N])
CASES = (("good", {}, "SEEING SPEAKER"), ("only decides", dict(eff=-.05), "NOT SHOWN"), ("no effect at all", dict(eff=-.2), "NOT SHOWN"), ("fails new places", dict(held=-.2), "CODE ONLY"), ("wrong word at 7, 10 only", dict(only_new=.5), "CODE ONLY"), ("blind", dict(sight=0.), "CODE ONLY"),
         ("cut short", dict(cut="S13L26"), None), ("arm swapped", dict(arm="S13N34"), None), ("altered speaker", dict(swap="S13L25"), None), ("wrong keys", dict(keys=1), None), ("wrong trainer", dict(trainer="00000000"), None))
def one(c):
    with tempfile.TemporaryDirectory() as R:
        make(R, **c[1]); r = subprocess.run([sys.executable, f"{H}/score2.py", R], capture_output=True, text=True); last = (r.stdout if r.returncode == 0 else r.stderr).strip().splitlines()[-1]
        good = (c[2] is None and r.returncode != 0 and "AssertionError" in last) or (c[2] is not None and r.returncode == 0 and f"-> {c[2]}" in last); return good, f"{'ok ' if good else 'BAD'} {c[0]:17s} exit {r.returncode} | {last[:230]}"
with cf.ThreadPoolExecutor(3) as ex: X = list(ex.map(one, CASES))
print("\n".join(x[1] for x in X)); sys.exit(0 if all(x[0] for x in X) else 1)
