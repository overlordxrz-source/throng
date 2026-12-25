def table_of(name):
    """(625, 8) P(word | place of the food). Direction codes: unif | perm:<s> | rand:<s> (one word per nearest line, any distance). A speaker file.npz, or
    top:FILE its favourite word per place | swap:FILE it is shown another bout's food | nodir:FILE direction hidden, distance kept | nodist:FILE distance hidden."""
    if name == "unif":
        return np.full((625, 8), 1 / 8.0)
    kind, _, s_ = name.partition(":")
    if kind in ("perm", "rand"):
        g = np.random.default_rng(int(s_)); return np.eye(8)[g.permutation(8) if kind == "perm" else g.integers(0, 8, 8)][SEC]
    P = np.load(s_ or name, allow_pickle=True)["P_next"]; assert P.shape == (625, 8), name
    if not s_:
        return P
    if kind == "top":
        return np.eye(8)[P.argmax(1)]
    Q = P.copy(); C = line_cells(_DS)
    if kind == "swap":
        Q[:] = P[C].mean((0, 1))
    elif kind == "nodir":
        for j in range(C.shape[1]):
            Q[C[:, j]] = P[C[:, j]].mean(0)
    elif kind == "nodist":
        for i in range(8):
            Q[C[i]] = P[C[i]].mean(0)
    else:
        raise ValueError(name)
    return Q


_DS = [4., 6., 8., 12.]


def line_cells(ds):
    return np.array([[(int(np.round(np.float32(d) * np.cos(np.float32(k * np.pi / 4)))) + 12) * 25 + int(np.round(np.float32(d) * np.sin(np.float32(k * np.pi / 4)))) + 12 for d in ds] for k in range(8)])


def words_of(P, ds):
    """distinct favourite words over the 8 lines; lines whose favourite word is the same at every distance; how much a call tells about direction (bits)."""
    C = line_cells(ds); M = P[C].mean(1); t = P[C].argmax(-1); pt = M.mean(0)
    return dict(words=len(set(M.argmax(1).tolist())), same=int((t == t[:, :1]).all(1).sum()), mi=round(float((M * np.log2((M + 1e-12) / (pt + 1e-12))).sum(1).mean()), 4), top=t.tolist())


def by_d(f, A_max=3000):
    b = bouts(f); q = b["hung"].astype(bool) & ~b["dem"].astype(bool) & (b["age"] >= A_max // 2); h = b["hate"][q].astype(bool); d = b["d"][q]
    return {str(int(x_)): [int(h[d == x_].sum()), int((d == x_).sum())] for x_ in sorted(set(d.tolist()))}


def spk_main(a, p, lives):
    global _DS
    VW = a.VW; _ANG[0] = a.ang; _AUD[0] = a.audit; assert a.dset, "say which distances"; ds = [float(x_) for x_ in a.dset.split(",")]; _DS = ds

    def fn(mode):
        return jax.jit(jax.vmap(lambda pp_, k, l1, l2: lives(pp_, k, l1, l2, mode), in_axes=(None, 0, None, None)))
    L = lambda P: jnp.asarray(np.log(np.asarray(P, np.float64) + 1e-12), jnp.float32)  # noqa: E731
    if a.spk == "eval":
        out = dict(cfg=vars(a), demo_bouts=DEMO_BOUTS, rows=[]); fs = {m: fn(m) for m in [int(x_) for x_ in a.modes.split(",")]}
        ks = jax.vmap(jax.random.PRNGKey)(jnp.arange(VW) + a.spk_seed * 1000 + 900000)
        for name in a.table.split(","):
            P = table_of(name)
            for m, f_ in fs.items():
                t0 = time.time(); f = f_(p, ks, L(P), L(P)); s = summary(f)
                out["rows"].append(dict(table=name, mode=m, w=words_of(P, ds), by_world=by_world(f), by_d=by_d(f), **s)); json.dump(out, open(a.out, "w"))
                print("SPKEVAL", name, "mode", m, json.dumps(s), f"{time.time() - t0:.0f}s", flush=True)
        return
    assert a.train_mode in (0, 4) and not a.ang, "train only with the speaker's own calls, on the lines"
    g = np.random.default_rng(a.spk_seed); th = net_init(g); mo = [0 * t for t in th]; v2 = [0 * t for t in th]; u0 = 0; hist = []
    if a.resume and os.path.exists(a.resume):
        z = np.load(a.resume, allow_pickle=True); th, mo, v2 = [[z[f"{n}{i}"] for i in range(4)] for n in ("th", "mo", "v2")]; u0, hist = int(z["u"]), list(z["hist"])
    run = fn(a.train_mode); t0 = time.time()
    for u in range(u0, min(a.updates, u0 + a.chunk)):
        P, h = net_fwd(th, EYE)
        f = jax.tree_util.tree_map(np.asarray, run(p, jax.vmap(jax.random.PRNGKey)(jnp.arange(VW) + 1000 * (u + 1) + 10_000_000 * (a.spk_seed + 1)), L(P), L(P)))
        s = summary(f); b = bouts(f); q = ~b["dem"].astype(bool); cell, tok = b["cell"][q], b["tok"][q]
        adv, sd = center(a.k_kin * b["bR"][q].astype(np.float64), cell, [b["es"][q].astype(np.float64), b["es"][q].astype(np.float64) ** 2, b["bi"][q] / 30.0])
        if a.permute_adv:
            adv = deal(adv, cell, [77, a.spk_seed, u])
        kin, D = dlogits(P, cell, tok, adv, a.spk_ent); th, mo, v2 = adam(th, mo, v2, net_grad(th, EYE, D, h), u, a.spk_lr)
        w = words_of(P, ds); rec = dict(u=u, mi=w["mi"], words=w["words"], same=w["same"], gkin=float(np.abs(kin).max()), sd=round(sd, 3), t=round(time.time() - t0, 1), **s); hist.append(rec)
        print("SPK", json.dumps(rec), flush=True)
        if (u + 1) % 5 == 0 or u + 1 == min(a.updates, u0 + a.chunk):
            np.savez(a.out + ".tmp.npz", u=u + 1, hist=np.array(hist, dtype=object), P=P, P_next=net_fwd(th, EYE)[0], **{f"{n}{i}": x[i] for n, x in (("th", th), ("mo", mo), ("v2", v2)) for i in range(4)}); os.replace(a.out + ".tmp.npz", a.out)
