"""Builds spk1.py from the pinned learner file (diagwt fadf095 w2/learner_w2_rl2.py) by exact, counted patches. Each patch
must match exactly the stated number of times, or nothing is written. The young's network, senses, memory and world are untouched."""
import os,re
src=open(os.path.expanduser("~/throng-backup/scratch/diagwt/w2/learner_w2_rl2.py")).read()
def sub(a,b,n=1):
    global src; assert src.count(a)==n,(src.count(a),a[:80]); src=src.replace(a,b)
# 1. the call: drawn at every bout open from the speaker's table lsp (8 sectors x 8 tokens, log-probabilities); no per-life code
sub("    def world_reset(key, dfront):\n","    def draw(kk, lsp):\n        return jax.random.categorical(kk, lsp[None], axis=-1, shape=(N, 8))\n\n    def world_reset(key, dfront, lsp):\n")
sub("        code = jax.vmap(lambda kk: jax.random.permutation(kk, 8))(jax.random.split(jax.random.fold_in(key, 3), N))\n","        code = draw(jax.random.fold_in(key, 3), lsp)\n")
sub("dem_on = opened & a.demonstrator & (jnp.zeros(N, jnp.int32) < K)","dem_on = opened & a.demonstrator & (DEMO_BOUTS > 0)")
sub("gen=jnp.zeros(N, bool), recw=jnp.zeros(N, bool))","gen=jnp.zeros(N, bool), recw=jnp.zeros(N, bool), lsp=lsp, lsp2=lsp, bR=jnp.zeros(N), bi=opened.astype(jnp.int32))")
sub("        code2 = jnp.where(dead[:, None], ncode, code); h3 =","        rc0 = draw(jax.random.fold_in(k4, 7), jnp.where(jnp.arange(8)[:, None] >= 0, c['lsp'], c['lsp'])); rc1 = draw(jax.random.fold_in(k4, 8), c['lsp2'])\n        rc_ = jnp.where((s3.age >= HALF)[:, None], rc1, rc0) if mode == 5 else rc0\n        code2 = jnp.where(opened[:, None], rc_, code); h3 =")
sub("jnp.where(opened, a.demonstrator & (jnp.take_along_axis(hcnt, tok_new[:, None], 1)[:, 0] <= K), c[\"dem_on\"] & ~closed)","jnp.where(opened, a.demonstrator & (hcnt.sum(1) <= DEMO_BOUTS), c[\"dem_on\"] & ~closed)")
# 2. the bout's own-drive return of the young (sum of its homeostatic reward from the call to the bout's close)
sub("        c2 = dict(s=s3,","        bR = c['bR'] + jnp.where(item['act'], r, 0.0); bi2 = jnp.where(dead, 0, c['bi']) + opened\n        c2 = dict(lsp=c['lsp'], lsp2=c['lsp2'], bR=jnp.where(item['act'] & ~closed, bR, 0.0), bi=bi2, s=s3,")
sub("        info_ = dict(x=x,","        info_ = dict(bR=bR, cl=closed, tok=tok_now, bi=c['bi'], sat0=item['sat'], x=x,")
# 3. evaluation lives driven from outside
i=src.index("    # ------------------------------------------------------------------ evaluation on the necessity lives / keys"); src=src[:i]+'''    def lives(pp_, key, lsp, lsp2, mode):
        c = dict(world_reset(key, float(a.eval_d_max), lsp), lsp2=lsp2)
        def body(c, k):
            c2, f = step(pp_, c, k, float(a.eval_d_max), mode)
            return c2, {k_: f[k_] for k_ in ("cl", "sec", "tok", "ate", "dem", "hung", "hate", "age", "dead", "bR", "es", "bi", "alive", "solw", "solwrong", "pd")}
        return jax.lax.scan(body, c, jax.random.split(jax.random.fold_in(key, 2), a.eval_steps))[1]
    spk_main(a, p, lives)


'''+open("spk_main.py").read()+'''

if __name__ == "__main__":
    main()
'''
sub("def main():\n","DEMO_BOUTS = int(os.environ.get('DEMO_BOUTS', '16'))\n\n\ndef main():\n")
sub('ap.add_argument("--out", required=True)','ap.add_argument("--out", required=True); spk_args(ap)')
src=src.replace("jnp.where(jnp.arange(8)[:, None] >= 0, c['lsp'], c['lsp'])","c['lsp']")
open("spk1.py","w").write(src); compile(src,"spk1.py","exec"); print("built",len(src))
