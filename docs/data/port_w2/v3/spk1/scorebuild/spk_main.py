def spk_args(ap):
    ap.add_argument("--spk", default="learn", choices=["learn", "eval"]); ap.add_argument("--table", default="unif")
    ap.add_argument("--table2", default=""); ap.add_argument("--updates", type=int, default=400); ap.add_argument("--k-kin", type=float, default=0.5)
    ap.add_argument("--spk-lr", type=float, default=0.05); ap.add_argument("--spk-ent", type=float, default=0.003); ap.add_argument("--spk-seed", type=int, default=0)
    ap.add_argument("--train-mode", type=int, default=0); ap.add_argument("--modes", default="0"); ap.add_argument("--VW", type=int, default=32); ap.add_argument("--resume", default=""); ap.add_argument("--chunk", type=int, default=10 ** 9)


def table_of(name):
    """(8, 8) P(token | sector): unif | perm:<s> | rand:<s> (random deterministic, may merge) | file.npy"""
    if name == "unif":
        return np.full((8, 8), 1 / 8.0)
    kind, _, s_ = name.partition(":")
    if kind in ("perm", "rand"):
        g = np.random.default_rng(int(s_)); t = g.permutation(8) if kind == "perm" else g.integers(0, 8, 8); return np.eye(8)[t]
    if kind == "mix":                                                      # mix:<p>:<s> = p on a one-to-one code's word, the rest spread evenly
        p_, s2 = s_.split(":"); t = np.random.default_rng(int(s2)).permutation(8); return float(p_) * np.eye(8)[t] + (1 - float(p_)) * (1 - np.eye(8)[t]) / 7
    if kind == "top":                                                      # top:<file.npz> = the learned table's top word per sector
        return np.eye(8)[np.load(s_, allow_pickle=True)["P_next"].argmax(1)]
    return np.load(name, allow_pickle=True)["P_next"] if name.endswith(".npz") else np.load(name)


def softmax(th):
    P = np.exp(th - th.max(1, keepdims=True)); return P / P.sum(1, keepdims=True)


def advantage(b, q, k):
    """k x the young's own drive reduction over the bout, minus a baseline known when the call is made; in units of its sd."""
    R = k * b["bR"][q].astype(np.float64); sec = b["sec"][q]
    X = np.concatenate([np.eye(8)[sec], b["es"][q][:, None], b["es"][q][:, None] ** 2, b["bi"][q][:, None] / 30.0], 1); adv = R - X @ np.linalg.lstsq(X, R, rcond=None)[0]
    sd = float(adv.std()); return (adv / sd if sd > 1e-9 else 0.0 * adv), sd


def signal(f, P):
    """Does the reward tell the usual word of a sector from an unusual one? (non-led bouts)"""
    b = bouts(f); q = ~b["dem"].astype(bool); adv, sd = advantage(b, q, 0.5); at = b["ate"][q].astype(bool); pr = b["tok"][q] == P.argmax(1)[b["sec"][q]]
    d = lambda x: [round(float(x[pr].mean() - x[~pr].mean()), 4), round(float((x[pr].var() / pr.sum() + x[~pr].var() / (~pr).sum()) ** .5), 4)]  # noqa: E731
    return dict(n=int(q.sum()), reach_pref=round(float(at[pr].mean()), 4), reach_other=round(float(at[~pr].mean()), 4), reach_diff_se=d(at.astype(float)), adv_diff_se=d(adv), adv_gain_per_hit=round(float(adv[at].mean() - adv[~at].mean()), 3), sd=round(sd, 3))


def bouts(f):
    """Flatten the closed bouts of a batch of lives; f[k]: (W, T, N)."""
    m = np.asarray(f["cl"]).astype(bool)
    return {k_: np.asarray(v_)[m] for k_, v_ in f.items()}


def summary(f, A_max=3000):
    b = bouts(f); nd = ~b["dem"].astype(bool); late = b["age"] >= A_max // 2; q = b["hung"].astype(bool) & nd & late
    allnd = b["hung"].astype(bool) & nd
    alive = float(np.asarray(f["alive"]).sum()); W_, _, N_ = np.asarray(f["cl"]).shape; early = np.asarray(f["dead"]).astype(bool) & (np.asarray(f["age"]) < A_max)
    return dict(nd=float(b["hate"][q].mean()) if q.any() else None, n=int(q.sum()), nd_all=float(b["hate"][allnd].mean()) if allnd.any() else None, n_all=int(allnd.sum()),
                nd_bysec=[round(float(b["hate"][q & (b["sec"] == s_)].mean()), 3) if (q & (b["sec"] == s_)).any() else None for s_ in range(8)],
                dem=float(b["ate"][~nd].mean()) if (~nd).any() else None, bouts=int(len(nd)), nd_bouts=int(nd.sum()), life=alive / (W_ * N_ + float(early.sum())),
                food=float(np.asarray(f["pd"]).sum() / alive * 1000), alive=alive,       # energy paid in per 1000 living steps (NI.paid, as in the v3 evals)
                wrong=float(np.asarray(f["solwrong"]).sum() / max(np.asarray(f["solw"]).sum(), 1)))


def by_world(f, A_max=3000):
    """Per-world counts for paired bootstraps over worlds (same keys for every table): nd hits, nd bouts, food, living steps."""
    c = np.asarray(f["cl"]).astype(bool) & np.asarray(f["hung"]).astype(bool) & ~np.asarray(f["dem"]).astype(bool) & (np.asarray(f["age"]) >= A_max // 2)
    ax = (1, 2); return dict(hit=(c & np.asarray(f["hate"]).astype(bool)).sum(ax).tolist(), n=c.sum(ax).tolist(), food=np.asarray(f["pd"]).sum(ax).tolist(), alive=np.asarray(f["alive"]).sum(ax).tolist(), early=(np.asarray(f["dead"]).astype(bool) & (np.asarray(f["age"]) < A_max)).sum(ax).tolist())


def mi_words(P):
    pt = P.mean(0); return float((P * np.log2((P + 1e-12) / (pt + 1e-12))).sum(1).mean()), len(set(P.argmax(1)))


def spk_main(a, p, lives):
    VW = a.VW
    def fn(mode):
        return jax.jit(jax.vmap(lambda pp_, k, l1, l2: lives(pp_, k, l1, l2, mode), in_axes=(None, 0, None, None)))
    L = lambda P: jnp.asarray(np.log(np.asarray(P, np.float64) + 1e-12), jnp.float32)  # noqa: E731
    if a.spk == "eval":
        out = dict(cfg=vars(a), demo_bouts=DEMO_BOUTS, rows=[]); fs = {m: fn(m) for m in [int(x_) for x_ in a.modes.split(",")]}
        ks = jax.vmap(jax.random.PRNGKey)(jnp.arange(VW) + a.spk_seed * 1000 + 900000)
        for name in a.table.split(","):
            P = table_of(name); P2 = table_of(a.table2) if a.table2 else P
            for m, f_ in fs.items():
                t0 = time.time(); f = f_(p, ks, L(P), L(P2)); s = summary(f)
                if name.startswith("mix"):
                    s["signal"] = signal(f, P)
                out["rows"].append(dict(table=name, table2=a.table2, mode=m, P=P.tolist(), mi_words=mi_words(P), by_world=by_world(f), **s)); json.dump(out, open(a.out, "w"))
                print("SPKEVAL", name, a.table2, "mode", m, "mi %.2f words %d" % mi_words(P), json.dumps(s), f"{time.time() - t0:.0f}s", flush=True)
        return
    assert a.train_mode in (0, 4), "never train with mode 3 / 5: the call would not be drawn from the speaker's table"
    g = np.random.default_rng(a.spk_seed); th = 0.01 * g.normal(size=(8, 8)); mo = np.zeros((8, 8)); v2 = np.zeros((8, 8)); u0 = 0; hist = []
    if a.resume and os.path.exists(a.resume):
        z = np.load(a.resume, allow_pickle=True); th, mo, v2, u0, hist = z["th"], z["mo"], z["v2"], int(z["u"]), list(z["hist"])
    run = fn(a.train_mode); t0 = time.time()
    for u in range(u0, min(a.updates, u0 + a.chunk)):
        P = softmax(th)
        f = jax.tree_util.tree_map(np.asarray, run(p, jax.vmap(jax.random.PRNGKey)(jnp.arange(VW) + 1000 * (u + 1) + 10_000_000 * (a.spk_seed + 1)), L(P), L(P)))
        s = summary(f); b = bouts(f); q = ~b["dem"].astype(bool); sec, tok = b["sec"][q], b["tok"][q]; adv, sd = advantage(b, q, a.k_kin)
        G = np.zeros((8, 8)); np.add.at(G, (sec, tok), adv); gs = np.zeros(8); np.add.at(gs, sec, adv); G = (G - gs[:, None] * P) / max(len(adv), 1)
        lp = np.log(P + 1e-12); H = -(P * lp).sum(1, keepdims=True); g_kin = float(np.abs(G).max()); G = G + a.spk_ent * (-P * (lp + H)) / 8
        mo = .9 * mo + .1 * G; v2 = .999 * v2 + .001 * G * G; th = th + a.spk_lr * (mo / (1 - .9 ** (u + 1))) / (np.sqrt(v2 / (1 - .999 ** (u + 1))) + 1e-8)
        mi, w = mi_words(P); rec = dict(u=u, mi=round(mi, 4), words=w, gkin=g_kin, sd=round(float(sd), 3), t=round(time.time() - t0, 1), **s); hist.append(rec)
        print("SPK", json.dumps(rec), flush=True)
        if (u + 1) % 5 == 0 or u + 1 == min(a.updates, u0 + a.chunk):
            np.savez(a.out + ".tmp.npz", th=th, mo=mo, v2=v2, u=u + 1, hist=np.array(hist, dtype=object), P=P, P_next=softmax(th)); os.replace(a.out + ".tmp.npz", a.out)
