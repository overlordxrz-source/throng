"""Checks of net.py and the cell map. Each has a control that must fail."""
import numpy as np, os
H = os.path.dirname(os.path.abspath(__file__)); exec(open(f"{H}/net.py").read()); M = open(f"{H}/spk2_main.py").read(); exec(M[M.index("_DS ="):M.index("def words_of")])
g = np.random.default_rng(0); th = net_init(g); th[2] *= 60; C = line_cells([4., 6., 8., 12.]); n = 600
s = g.integers(0, 8, n); c = C[s, g.integers(0, 4, n)]; P, h = net_fwd(th, EYE); t = np.array([g.choice(8, p=P[i]) for i in c]); R = g.normal(size=n) + (t == s); ex = [g.random(n), g.random(n)]
adv, _ = center(R, c, ex); print("credit mean per place, max:", max(abs(adv[c == k].mean()) for k in set(c)))
def J(th, ent):                                                            # the objective whose gradient we claim
    P, _ = net_fwd(th, EYE); lp = np.log(P + 1e-12); f = np.bincount(c, minlength=625) / n; return (adv * lp[c, t]).sum() / n + ent * (f * -(P * lp).sum(1)).sum()
_, D = dlogits(P, c, t, adv, .03); G = net_grad(th, EYE, D, h); bad = 0
for i in range(4):
    for _ in range(12):
        k = tuple(g.integers(0, x) for x in th[i].shape); e = 1e-5; a = [x.copy() for x in th]; b = [x.copy() for x in th]; a[i][k] += e; b[i][k] -= e; bad = max(bad, abs((J(a, .03) - J(b, .03)) / (2 * e) - G[i][k]))
print("gradient against finite differences, max error:", bad, "| control (wrong entropy):", max(abs(x).max() for x in [p - q for p, q in zip(G, net_grad(th, EYE, dlogits(P, c, t, adv, 0.)[1], h))]))
Z = [net_grad(th, EYE, dlogits(P, c, t, deal(adv, c, [77, 1, u]), 0.)[0], h)[0] for u in range(4000)]; m = np.mean(Z, 0); sd = np.std(Z, 0); true = net_grad(th, EYE, dlogits(P, c, t, adv, 0.)[0], h)[0]
print("null: mean gradient over 4000 deals in standard errors, rms:", float(np.sqrt(np.mean((m / (sd / 4000 ** .5)) ** 2))), "(1 = zero mean) | the undealt gradient on the same scale:", float(np.sqrt(np.mean((true / (sd / 4000 ** .5)) ** 2))))
x = deal(adv, c, [77, 1, 2]); print("deal keeps every place's credits:", all(np.allclose(np.sort(x[c == k]), np.sort(adv[c == k])) for k in set(c)), "| moved:", float((x != adv).mean()), "| repeatable:", (x == deal(adv, c, [77, 1, 2])).all())
print("places on the lines:", len(set(C.ravel())), "of 32; held-out 7 and 10 shared with training:", len(set(C.ravel()) & set(line_cells([7., 10.]).ravel())), "| nearest line right:", all((SEC[C[k]] == k).all() for k in range(8)))
print("eye: receptors", EYE.shape[1], "smallest difference between two training places:", round(float(min(np.abs(EYE[a] - EYE[b]).max() for a in C.ravel() for b in C.ravel() if a != b)), 3))
