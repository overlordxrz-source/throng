"""SPK-2 trainer: the frozen SPK-1b trainer with the direction table replaced by a small network that sees the food (net.py, spk2_main.py). The call is drawn from a CELL table (item position relative to the bout
start, 25 x 25 cells -> 8 words) in place of the direction table, plus --ang 1 (food at any angle, not only the eight lines) and --dset (distances
drawn evenly from a list). The noise of the draw is unchanged, so at --ang 0 and one distance a direction code must give the SPK-1b numbers exactly."""
import hashlib, os
H = os.path.dirname(os.path.abspath(__file__)); src = open(f"{H}/../spk1/b/spk1b.py").read(); assert hashlib.sha256(src.encode()).hexdigest().startswith("bca83cdf")
def sub(a, b):
    global src; assert src.count(a) == 1, (src.count(a), a[:80]); src = src.replace(a, b)
sub("DEMO_BOUTS = int(os.environ.get('DEMO_BOUTS', '16'))\n", '''DEMO_BOUTS = int(os.environ.get('DEMO_BOUTS', '16'))
_ANG = [0]; _AUD = [0]


def _place(key, start, dfn, L):
    """named_item.place, or (--ang 1) the same with the angle moved evenly within +-22.5 deg of the drawn line; sec stays the nearest line (bookkeeping only).
    --audit 2 scrambles that label and moves nothing: with the draw noise shared (--audit 1 and 2) every life must come out identical."""
    k1, k2 = jax.random.split(key); N = start.shape[0]; sec = jax.random.randint(k1, (N,), 0, 8); d = dfn(k2); ang = sec * (jnp.pi / 4)
    if _ANG[0]:
        ang = ang + jax.random.uniform(jax.random.fold_in(k1, 1), (N,), minval=-jnp.pi / 8, maxval=jnp.pi / 8)
    if _AUD[0] == 2:
        sec = (3 * sec + 5) % 8
    return sec, d, (start + jnp.stack([jnp.round(d * jnp.cos(ang)), jnp.round(d * jnp.sin(ang))], -1).astype(jnp.int32)) % L


NI.place = _place


def cell_of(pos, start, L):
    o = jnp.clip(NI.torus(pos - start, L), -12, 12) + 12; return o[:, 0] * 25 + o[:, 1]
''')
sub("    def draw(kk, lsp):\n        return jax.random.categorical(kk, lsp[None], axis=-1, shape=(N, 8))\n", "    def draw(kk, lsp, it):\n        return jax.random.categorical(kk, lsp[cell_of(it['pos'], it['start'], L)][:, None, :], axis=-1, shape=(N, 1 if _AUD[0] else 8)) * jnp.ones((1, 8), jnp.int32)\n")
sub("code = draw(jax.random.fold_in(key, 3), lsp)", "code = draw(jax.random.fold_in(key, 3), lsp, item)")
sub("rc0 = draw(jax.random.fold_in(k4, 7), c['lsp']); rc1 = draw(jax.random.fold_in(k4, 8), c['lsp2'])", "rc0 = draw(jax.random.fold_in(k4, 7), c['lsp'], item2); rc1 = draw(jax.random.fold_in(k4, 8), c['lsp2'], item2)")
sub("        if a.d_fixed:\n", "        if a.dset:\n            ds = jnp.asarray([float(x_) for x_ in a.dset.split(',')]); return lambda k: ds[jax.random.randint(k, (N,), 0, len(ds))]\n        if a.d_fixed:\n")
sub("info_ = dict(bR=bR,", "info_ = dict(cell=cell_of(item['pos'], item['start'], L), bR=bR,")
sub('"bi", "alive",', '"bi", "cell", "d", "alive",')
sub('ap.add_argument("--train-mode", type=int, default=0);', 'ap.add_argument("--train-mode", type=int, default=0); ap.add_argument("--ang", type=int, default=0); ap.add_argument("--dset", default="");')
sub('ap.add_argument("--dset", default="");', 'ap.add_argument("--dset", default=""); ap.add_argument("--audit", type=int, default=0);')
def cut(a, b, new):
    global src; assert src.count(a) == 1 and src.count(b) == 1; i, j = src.index(a), src.index(b); assert i < j; src = src[:i] + new + src[j:]
main_ = open(f"{H}/spk2_main.py").read(); k_ = main_.index("def by_d(")
cut("def table_of(name):", "def signal(f, P):", open(f"{H}/net.py").read() + "\n\n" + main_[:k_])
cut("def signal(f, P):", "def bouts(f):", "")
cut("def mi_words(P):", 'if __name__ == "__main__":', main_[k_:] + "\n\n")
open(f"{H}/spk2.py", "w").write(src); compile(src, "spk2.py", "exec"); print("built", hashlib.sha256(src.encode()).hexdigest()[:16])
