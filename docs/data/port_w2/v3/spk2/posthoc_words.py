"""POST HOC (Dec 26, after the registered score was read; no claim rests on it). usage: posthoc_words.py RUNS_DIR
1. Does the number of distinct words explain the learned speakers' lead over the 60 random committed codes?
2. When two directions share a word, are they neighbours? (lines are 45 degrees apart; a random sharing pair is adjacent with chance 2/7)"""
import json, sys
import numpy as np
R = sys.argv[1]; mode = lambda x: max(sorted(set(x)), key=x.count) if isinstance(x, list) else x
def pairs(top):
    t = [mode(x) for x in top]; s = [(i - j) % 8 in (1, 7) for i in range(8) for j in range(i) if t[i] == t[j]]; return sum(s), len(s)
for li in ("s13", "s11"):
    H, C, W = {}, {}, {}
    for k in (40, 41, 42, 43):
        for r in json.load(open(f"{R}/score_{li}/k{k}.json"))["rows"]:
            t = r["table"].split("/")[-1].replace(".npz", ""); H[t] = H.get(t, 0) + sum(r["by_world"]["hit"]); C[t] = C.get(t, 0) + sum(r["by_world"]["n"]); W[t] = r["w"]
    v = {t: H[t] / C[t] for t in H}; Q = [t for t in v if t.startswith("rand")]; L = sorted(t for t in v if t.startswith("S13L")); N = sorted(t for t in v if t.startswith("S13N"))
    f = lambda t: [1, W[t]["words"], *pairs(W[t]["top"])]; X, XL = np.array([f(t) for t in Q], float), np.array([f(t) for t in L], float); y, yl = np.array([v[t] for t in Q]), np.array([v[t] for t in L])
    print(f"\n{li}: learned {yl.mean():.3f}, random {y.mean():.3f}, gap {yl.mean() - y.mean():.3f}; distinct words learned {XL[:, 1].mean():.2f}, random {X[:, 1].mean():.2f}")
    for nm, c in (("words", [0, 1]), ("words + neighbour sharing", [0, 1, 2, 3])):
        b, *_ = np.linalg.lstsq(X[:, c], y, rcond=None); e = y - X[:, c] @ b; d = yl - XL[:, c] @ b
        print(f"  fit on random codes by {nm}: R2 {1 - e.var() / y.var():.3f}; learned minus fit: mean {d.mean():+.3f}, {d.round(3).tolist()}")
    for nm, T in (("learned", L), ("dealt", N), ("random", Q)):
        a = [pairs(W[t]["top"]) for t in T]; print(f"  sharing pairs that are neighbours, {nm}: {sum(x[0] for x in a)} of {sum(x[1] for x in a)}")
