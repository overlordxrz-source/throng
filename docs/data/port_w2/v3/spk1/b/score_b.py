"""SPK-1b scorer (written before any run). usage: score_b.py DIR   DIR holds <NAME>/<NAME>.npz + provenance.json and score_s13/, score_s11/.
Unit = the training seed. PRIMARY per listener: nd reach pooled over key sets 10-13 (128 worlds), 5 learned against 5 null speakers, exact one-sided
rank-sum test, pass at p < .05. Everything else is secondary. Refuses unfinished, mislabelled or altered tables."""
import hashlib, itertools, json, sys
import numpy as np
R = sys.argv[1]; J = lambda f: json.load(open(f"{R}/{f}")); SEEDS = range(4, 9); KS = (10, 11, 12, 13)
def p_rank(a, b):                                                          # exact, one-sided: learned higher; ties count half
    x = np.array(list(a) + list(b)); U = lambda i: sum((x[k] > x[j]) + .5 * (x[k] == x[j]) for k in i for j in set(range(len(x))) - set(i))
    o = U(range(len(a))); al = [U(i) for i in itertools.combinations(range(len(x)), len(a))]; return o, float(np.mean(np.array(al) >= o - 1e-9))
ok = {}
for li in ("s13", "s11"):
    sha = J(f"score_{li}/tables_sha256.json"); words = {}
    for k in "LN":
        for s in SEEDS:
            n = f"{li.upper()}{k}{s}"; f = f"{R}/{n}/{n}.npz"; z = np.load(f, allow_pickle=True); pv = J(f"{n}/provenance.json")
            assert int(z["u"]) == 600 and [h["u"] for h in z["hist"]] == list(range(600)), f"{n}: not final"
            assert (pv["seed"], pv["listener"], pv["null"], pv["trainer"]) == (s, li, int(k == "N"), "bca83cdf"), f"{n}: wrong provenance"
            assert hashlib.sha256(open(f, "rb").read()).hexdigest() == sha[n], f"{n}: not the table that was scored"
            words[n] = len(set(z["P_next"].argmax(1)))
    H, C, SETS = {}, {}, []
    for ks in KS:
        d = J(f"score_{li}/k{ks}.json"); assert d["cfg"]["spk_seed"] == ks and f"/{li}/{li}_10e7.params" in d["cfg"]["init_params"], "wrong keys or listener"; one = {}
        for r in d["rows"]:
            t = r["table"].split("/")[-1].replace(".npz", ""); assert r["mode"] == 0 and len(r["by_world"]["n"]) == 32; h, c = sum(r["by_world"]["hit"]), sum(r["by_world"]["n"]); H[t] = H.get(t, 0) + h; C[t] = C.get(t, 0) + c; one[t] = h / c
        SETS.append(one)
    nd = {t: H[t] / C[t] for t in H}; rnd = [nd[f"rand:{i}"] for i in range(60)]; p95 = float(np.percentile(rnd, 95)); c9 = .9 * np.mean([nd[f"perm:{i}"] for i in range(3)])
    L, N = [[nd[f"{li.upper()}{k}{s}"] for s in SEEDS] for k in "LN"]; U, p = p_rank(L, N); ok[li] = p < .05; sh = {r["table"].split("/")[-1][:-4]: r["nd"] for r in J(f"score_{li}/shuffled.json")["rows"]}
    print(f"\n== {li.upper()}: uniform {nd['unif']:.3f}  one-to-one {c9 / .9:.3f}  random median {np.median(rnd):.3f} p95 {p95:.3f}  complete bar {c9:.3f}")
    for k in "LN":
        for s in SEEDS:
            t = f"{li.upper()}{k}{s}"; print(f"{t} nd {nd[t]:.3f} n {C[t]} sets {[round(o[t], 3) for o in SETS]} words {words[t]} beats {sum(x < nd[t] for x in rnd)}/60 emerges {nd[t] > p95} complete {nd[t] >= c9} shuffled {sh[t]:.3f}")
    for t in ("L1", "L2", "L3", "D1"):
        if t in nd: print(f"(earlier, reported apart) {t} nd {nd[t]:.3f} beats {sum(x < nd[t] for x in rnd)}/60 emerges {nd[t] > p95}")
    print(f"PRIMARY {li.upper()}: learned mean {np.mean(L):.3f}, null mean {np.mean(N):.3f}, U {U:.1f} of 25, exact one-sided p {p:.4f} -> {'PASS' if ok[li] else 'FAIL'}")
    W = [[words[f"{li.upper()}{k}{s}"] for s in SEEDS] for k in "LN"]; print(f"secondary, distinct words: learned {W[0]} null {W[1]} p {p_rank(*W)[1]:.4f}")
print(f"\nVERDICT: S13 {'PASS' if ok['s13'] else 'FAIL'}, S11 {'PASS' if ok['s11'] else 'FAIL'}:", "learning effect with both listeners" if all(ok.values()) else "holds for S13 only" if ok["s13"] else "no learning effect shown on S13")
