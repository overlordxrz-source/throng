"""SPK-2 step 0 (oracle, nothing trained): the frozen SPK-1b trainer with the call drawn from a CELL table (item position relative to the bout
start, 25 x 25 cells -> 8 words) in place of the direction table, plus --ang 1 (food at any angle, not only the eight lines) and --dset (distances
drawn evenly from a list). The noise of the draw is unchanged, so at --ang 0 and one distance a direction code must give the SPK-1b numbers exactly."""
import hashlib, os
H = os.path.dirname(os.path.abspath(__file__)); src = open(f"{H}/../spk1/b/spk1b.py").read(); assert hashlib.sha256(src.encode()).hexdigest().startswith("bca83cdf")
def sub(a, b):
    global src; assert src.count(a) == 1, (src.count(a), a[:80]); src = src.replace(a, b)
sub("DEMO_BOUTS = int(os.environ.get('DEMO_BOUTS', '16'))\n", '''DEMO_BOUTS = int(os.environ.get('DEMO_BOUTS', '16'))
_ANG = [0]


def _place(key, start, dfn, L):
    """named_item.place, or (--ang 1) the same with the angle moved evenly within +-22.5 deg of the drawn line; sec stays the nearest line (bookkeeping only)."""
    k1, k2 = jax.random.split(key); N = start.shape[0]; sec = jax.random.randint(k1, (N,), 0, 8); d = dfn(k2); ang = sec * (jnp.pi / 4)
    if _ANG[0]:
        ang = ang + jax.random.uniform(jax.random.fold_in(k1, 1), (N,), minval=-jnp.pi / 8, maxval=jnp.pi / 8)
    return sec, d, (start + jnp.stack([jnp.round(d * jnp.cos(ang)), jnp.round(d * jnp.sin(ang))], -1).astype(jnp.int32)) % L


NI.place = _place


def cell_of(pos, start, L):
    o = jnp.clip(NI.torus(pos - start, L), -12, 12) + 12; return o[:, 0] * 25 + o[:, 1]
''')
sub("    def draw(kk, lsp):\n        return jax.random.categorical(kk, lsp[None], axis=-1, shape=(N, 8))\n", "    def draw(kk, lsp, it):\n        return jax.random.categorical(kk, lsp[cell_of(it['pos'], it['start'], L)][:, None, :], axis=-1, shape=(N, 8))\n")
sub("code = draw(jax.random.fold_in(key, 3), lsp)", "code = draw(jax.random.fold_in(key, 3), lsp, item)")
sub("rc0 = draw(jax.random.fold_in(k4, 7), c['lsp']); rc1 = draw(jax.random.fold_in(k4, 8), c['lsp2'])", "rc0 = draw(jax.random.fold_in(k4, 7), c['lsp'], item2); rc1 = draw(jax.random.fold_in(k4, 8), c['lsp2'], item2)")
sub("        if a.d_fixed:\n", "        if a.dset:\n            ds = jnp.asarray([float(x_) for x_ in a.dset.split(',')]); return lambda k: ds[jax.random.randint(k, (N,), 0, len(ds))]\n        if a.d_fixed:\n")
sub("info_ = dict(bR=bR,", "info_ = dict(cell=cell_of(item['pos'], item['start'], L), bR=bR,")
sub('"bi", "alive",', '"bi", "cell", "d", "alive",')
sub('ap.add_argument("--train-mode", type=int, default=0);', 'ap.add_argument("--train-mode", type=int, default=0); ap.add_argument("--ang", type=int, default=0); ap.add_argument("--dset", default="");')
sub("    VW = a.VW\n", "    VW = a.VW; _ANG[0] = a.ang; assert a.spk == 'eval', 'oracle build: no training'; xy = np.stack(np.meshgrid(np.arange(-12, 13), np.arange(-12, 13), indexing='ij'), -1).reshape(-1, 2); SEC = np.round(np.arctan2(xy[:, 1], xy[:, 0]) / (np.pi / 4)).astype(int) % 8\n")
sub("P = table_of(name); P2 = table_of(a.table2) if a.table2 else P", "P = table_of(name)[SEC]; P2 = table_of(a.table2)[SEC] if a.table2 else P")
sub("P=P.tolist(), mi_words=mi_words(P), by_world=by_world(f), **s))", "by_world=by_world(f), by_geo=by_geo(f, xy), **s))")
sub("def mi_words(P):", '''def by_geo(f, xy, A_max=3000):
    """nd reach by distance and by angle off the nearest line (deg): {d: {bin: [hits, bouts]}}"""
    b = bouts(f); q = b["hung"].astype(bool) & ~b["dem"].astype(bool) & (b["age"] >= A_max // 2); o = xy[b["cell"][q]]; h = b["hate"][q].astype(bool); d = b["d"][q]
    an = np.degrees(np.arctan2(o[:, 1], o[:, 0])); off = np.abs((an + 22.5) % 45 - 22.5); bn = np.minimum((off // 5.625).astype(int), 3)
    return {str(int(dd)): {int(k): [int(h[(d == dd) & (bn == k)].sum()), int(((d == dd) & (bn == k)).sum())] for k in range(4)} for dd in sorted(set(d.tolist()))}


def mi_words(P):''')
open(f"{H}/oracle.py", "w").write(src); compile(src, "oracle.py", "exec"); print("built", hashlib.sha256(src.encode()).hexdigest()[:16])
