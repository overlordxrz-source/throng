"""SPK-2 scorer (written before any run). usage: score2.py DIR   DIR holds <NAME>/<NAME>.npz + provenance.json and score_s13/, score_s11/.
Unit = the training seed. Refuses unfinished, mislabelled or altered speakers. Readings: DESIGN.md."""
TRAINER = "afb482ce"
import hashlib, itertools, json, sys
import numpy as np
R = sys.argv[1]; J = lambda f: json.load(open(f"{R}/{f}")); LS, NS = [f"S13L{s}" for s in range(20, 28)], [f"S13N{s}" for s in range(30, 38)]
LISTENER = dict(s13="da12aecdbcff6e8f57f5a4b5544e6632fb11712768b1602638c474a5ef2f8fe1", s11="c7e58809d94e9262feb34560715b8798eadf475a9f9beed1d0c4ca3cb17a867e")
def p_rank(a, b):                                                          # one-sided rank-sum, a higher; exact for 8 v 8, else 200,000 seeded relabelings; ties count half
    x = np.array(list(a) + list(b), float); r = np.array([(x < v).sum() + ((x == v).sum() + 1) / 2 for v in x]); k = len(a); o = r[:k].sum()
    if len(x) <= 16:
        return float(np.mean([r[list(i)].sum() >= o - 1e-9 for i in itertools.combinations(range(len(x)), k)]))
    g = np.random.default_rng(0); return float((1 + sum(g.permutation(r)[:k].sum() >= o - 1e-9 for _ in range(200000))) / 200001)
def load(li, names, ds, mode=0, at=None):                                           # pooled nd reach per table over the named key sets
    H, C = {}, {}
    for nm in names:
        d = J(f"score_{li}/{nm}.json"); c = d["cfg"]; assert c["spk_seed"] == int(nm[-2:]) and c["dset"] == ds and c["ang"] == 0 and c["audit"] == 0 and f"/{li}/{li}_10e7.params" in c["init_params"], f"{li} {nm}: wrong keys, distances or listener"
        for r in d["rows"]:
            assert r["mode"] == mode and len(r["by_world"]["n"]) == 32; k, _, f = r["table"].rpartition(":") if "/" in r["table"] else ("", "", r["table"]); t = (k + ":" if k else "") + f.split("/")[-1].replace(".npz", "")
            hn = [(sum(r["by_world"]["hit"]), sum(r["by_world"]["n"]))] if at is None else [r["by_d"][x] for x in at]; H[t] = H.get(t, 0) + sum(x[0] for x in hn); C[t] = C.get(t, 0) + sum(x[1] for x in hn); W[t] = r["w"]
    return {t: H[t] / max(C[t], 1) for t in H}
W = {}; sha = {li: J(f"score_{li}/tables_sha256.json") for li in LISTENER}
for li in LISTENER:
    pv = J(f"score_{li}/provenance.json"); assert pv["trainer"] == TRAINER and pv["listener_sha"] == LISTENER[li], f"score {li}: wrong provenance"
for n in LS + NS:
    f = f"{R}/{n}/{n}.npz"; z = np.load(f, allow_pickle=True); pv = J(f"{n}/provenance.json")
    assert int(z["u"]) == 600 and [h["u"] for h in z["hist"]] == list(range(600)), f"{n}: not final"
    assert (pv["seed"], pv["listener"], pv["null"], pv["trainer"], pv["dset"], pv["listener_sha"]) == (int(n[4:]), "s13", int(n[3] == "N"), TRAINER, "4,6,8,12", LISTENER["s13"]), f"{n}: wrong provenance"
    assert all(sha[li][n] == hashlib.sha256(open(f, "rb").read()).hexdigest() for li in LISTENER), f"{n}: not the speaker that was scored"
RND = [f"rand:{i}" for i in range(60)]; g = lambda d, ns: [d[n] for n in ns]; m = lambda x: float(np.mean(x)); ok = {}
def compare(tag, d):
    L, N, Q = g(d, LS), g(d, NS), g(d, RND); p1, p2 = p_rank(L, N), p_rank(L, Q); one = m(g(d, [f"perm:{i}" for i in range(3)])); p95 = float(np.percentile(Q, 95))
    print(f"\n{tag}: uniform {d['unif']:.3f}  random codes {m(Q):.3f} (p95 {p95:.3f})  one-to-one {one:.3f}\n  learned {m(L):.3f} {[round(x, 3) for x in L]}\n  dealt   {m(N):.3f} {[round(x, 3) for x in N]}\n  learned > dealt p {p1:.5f}   learned > random committed codes p {p2:.5f}   above random p95: {sum(x > p95 for x in L)} of 8   at the .9 bar: {sum(x >= .9 * one for x in L)} of 8"); return p1 < .05, p2 < .05
d = load("s13", ["k40", "k41", "k42", "k43"], "4,6,8,12"); ok["reward"], ok["beyond deciding"] = compare("S13, training distances (PRIMARY)", d); w0 = dict(W)
h = load("s13", ["held44", "held45"], "4,6,8,12,4,6,8,12,7,10", at=("7", "10")); a, b = compare("S13, distances never trained (7, 10)", h); ok["new distances"] = a and b; wh = dict(W)
k = load("s13", ["k40"], "4,6,8,12"); s = load("s13", ["sight40"], "4,6,8,12"); c = {x: sum(k[n] > s[f"{x}:{n}"] for n in LS) for x in ("swap", "nodir", "nodist")}; ok["uses direction in sight"] = min(c["swap"], c["nodir"]) >= 7
print("\nsight controls, learned, key set 40: true", round(m(g(k, LS)), 3), "| " + " | ".join(f"{x} {m([s[f'{x}:{n}'] for n in LS]):.3f} (true higher in {c[x]} of 8)" for x in c))
print("\ndistinct words: learned", [w0[n]["words"] for n in LS], "dealt", [w0[n]["words"] for n in NS], f"p {p_rank([w0[n]['words'] for n in LS], [w0[n]['words'] for n in NS]):.5f}")
print("lines with one word at every training distance: learned", [w0[n]["same"] for n in LS], "dealt", [w0[n]["same"] for n in NS]); print("lines whose word at 7 and 10 is the training word at every distance: learned", [sum(set(x) == {y[0]} and len(set(y)) == 1 for x, y in zip(w0[n]["top"], [t_[-2:] for t_ in wh[n]["top"]])) for n in LS])
t = load("s13", ["top40", "top41"], "4,6,8,12"); u = load("s13", ["k40", "k41"], "4,6,8,12"); TL, TN = [t[f"top:{n}"] for n in LS], [t[f"top:{n}"] for n in NS]
print(f"favourite word only (secondary): learned {m(TL):.3f}, dealt {m(TN):.3f}, p {p_rank(TL, TN):.5f}; learned > random codes p {p_rank(TL, g(u, RND)):.5f}"); sh = load("s13", ["shuffled40"], "4,6,8,12", 3); print(f"shuffled calls: learned {m(g(sh, LS)):.3f}, dealt {m(g(sh, NS)):.3f}")
print("transfer (secondary):", "both pass" if all(compare("S11, never used in training", load("s11", ["k40", "k41", "k42", "k43"], "4,6,8,12"))) else "not both")
print("\nVERDICT:", ok, "->", "SEEING SPEAKER" if all(ok.values()) else "CODE ONLY (reward shapes words; sight or new places not shown)" if ok["reward"] and ok["beyond deciding"] else "NOT SHOWN")
