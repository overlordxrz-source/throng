XY = np.stack(np.meshgrid(np.arange(-12, 13), np.arange(-12, 13), indexing="ij"), -1).reshape(-1, 2)      # the 625 places the food can be, relative to the parent
SEC = np.round(np.arctan2(XY[:, 1], XY[:, 0]) / (np.pi / 4)).astype(int) % 8                              # nearest line: scoring and bookkeeping ONLY, never an input


def eye():
    """The parent's sight: 49 blurred receptors on a square 7 x 7 grid (spacing 4 cells, blur 3 cells), each reporting how close the food is to it.
    No angle, no direction, no distance is computed for the speaker."""
    c = np.stack(np.meshgrid(np.arange(-12, 13, 4), np.arange(-12, 13, 4), indexing="ij"), -1).reshape(-1, 2)
    return np.exp(-((XY[:, None] - c[None]) ** 2).sum(-1) / (2 * 3.0 ** 2))


EYE = eye(); HID = 32


def net_init(g):
    return [g.normal(size=(49, HID)) * .5, np.zeros(HID), .01 * g.normal(size=(HID, 8)), np.zeros(8)]


def net_fwd(th, X):
    h = np.tanh(X @ th[0] + th[1]); lg = h @ th[2] + th[3]; P = np.exp(lg - lg.max(1, keepdims=True)); return P / P.sum(1, keepdims=True), h


def net_grad(th, X, D, h):
    """Ascent gradient for d(objective)/d(logits) = D, one row per place."""
    b = (D @ th[2].T) * (1 - h ** 2); return [X.T @ b, b.sum(0), h.T @ D, D.sum(0)]


def dlogits(P, cell, tok, adv, ent):
    """REINFORCE plus the entropy bonus, per place; both weighted by how often the place came up."""
    n = max(len(adv), 1); D = np.zeros_like(P); np.add.at(D, (cell, tok), adv); s = np.zeros(len(P)); np.add.at(s, cell, adv); D -= s[:, None] * P
    kin = D / n; lp = np.log(P + 1e-12); H = -(P * lp).sum(1, keepdims=True); f = np.bincount(cell, minlength=len(P))[:, None] / n
    return kin, kin + ent * f * (-P * (lp + H))


def adam(th, mo, v2, G, u, lr):
    mo = [.9 * m + .1 * g for m, g in zip(mo, G)]; v2 = [.999 * v + .001 * g * g for v, g in zip(v2, G)]
    return [t + lr * (m / (1 - .9 ** (u + 1))) / (np.sqrt(v / (1 - .999 ** (u + 1))) + 1e-8) for t, m, v in zip(th, mo, v2)], mo, v2


def deal(adv, cell, key):
    """The null: credit dealt at random among the bouts whose food was at the very same place."""
    g = np.random.default_rng(key); o = np.argsort(cell, kind="stable"); r = np.lexsort((g.random(len(cell)), cell)); out = adv.copy(); out[o] = adv[r]; return out


def center(R, cell, extra):
    """Credit = return minus a baseline (one level per place, plus what was known at the call); mean 0 at every place; in sd units."""
    u_, i = np.unique(cell, return_inverse=True); n = np.bincount(i); m = lambda x: x - (np.bincount(i, x) / n)[i]  # noqa: E731
    r = m(R); E = np.stack([m(x) for x in extra], 1); a = r - E @ np.linalg.lstsq(E, r, rcond=None)[0]; sd = float(a.std()); return (a / sd if sd > 1e-9 else 0 * a), sd
