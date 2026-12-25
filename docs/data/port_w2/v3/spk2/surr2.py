"""Free tuning surrogate for SPK-2 (before any real run): the SPK-1 surrogate's measured listener curve, food on 8 lines x distances, the network speaker.
usage: surr2.py LR ENT UPD NULL(0|1) SEEDS"""
import numpy as np, sys, os
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "net.py")).read())
lr, ent, U, null, S = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
GAIN = float(os.environ.get("GAIN", ".47")); Q = [0, .0375, .075, .125, .30, .475, .7375, 1.]; RR = [.03, .03, .045, .052, .14, .234, .549, .86]
cells = lambda ds: np.array([[(round(d * np.cos(k * np.pi / 4)) + 12) * 25 + round(d * np.sin(k * np.pi / 4)) + 12 for d in ds] for k in range(8)])  # noqa: E731
TR, HO = cells([4, 6, 8, 12]), cells([7, 10])
def reach(P, C):
    p = P[C].mean(1); q = P[TR].mean(1); q = q / q.sum(0, keepdims=True); return float((p * np.interp(q, Q, RR)).sum(1).mean())
def run(seed):
    g = np.random.default_rng(seed); th = net_init(g); mo = [0 * t for t in th]; v2 = [0 * t for t in th]; tr = []
    for u in range(U):
        P, h = net_fwd(th, EYE); r0 = reach(P, TR); tr.append(r0); n = int(440 + 953 * min(max((r0 - .05) / .81, 0), 1))
        s = g.integers(0, 8, n); c = TR[s, g.integers(0, TR.shape[1], n)]; t = np.minimum((g.random((n, 1)) > P[c].cumsum(1)).sum(1), 7)
        q = P[TR].mean(1); q = q / q.sum(0, keepdims=True); R = np.interp(q, Q, RR)[s, t]; r = GAIN * (g.random(n) < R) + g.normal(size=n)
        a, _ = center(r, c, [g.random(n)]);
        if null: a = deal(a, c, [77, seed, u])
        _, D = dlogits(P, c, t, a, ent); th, mo, v2 = adam(th, mo, v2, net_grad(th, EYE, D, h), u, lr)
    P, _ = net_fwd(th, EYE); return tr, reach(P, HO), len(set(P[TR].mean(1).argmax(1)))
X = [run(s) for s in range(S)]; f = lambda u: [round(float(np.mean([x[0][u] for x in X])), 2)]  # noqa: E731
print(f"lr {lr:g} ent {ent:g} null {null}: mean reach at " + ' '.join(f"{u}:{f(u)[0]}" for u in range(199, U, 200)) + f" | final {sorted(round(x[0][-1], 2) for x in X)} heldout {np.mean([x[1] for x in X]):.2f} words {sorted(x[2] for x in X)}", flush=True)
