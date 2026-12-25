"""COPY for the post-chain learner screen (Cam / M Nov 16 ~19:00Z): learner_w2_rl.py + the chain's oracle levers, each
default off (off = learner_w2_rl.py): --reinit-out (a'), --no-nav (b'), --ent-bout E [--ent-anneal S] (O-X / O-X').

RELABEL VARIANT (Cam Nov 16 ~10:15Z, M-approved 10:46Z, stage 1 only): a copy of learner_w2_la.py with --head-relabel-token
(w2/relabel.py): the head target at every hearing of token X = the sector of a SOLVED record of X from this life, from the
young's own record buffer only; masked if none. Default off = learner_w2_la.py.

LOOKAHEAD VARIANT (Cam Nov 16 ~01:00): a copy of learner_w2_kv.py (left untouched while seed 2 runs) with
--lookahead p / --la-max (w2/lookahead.py: with p a bout's d is drawn from frontier+1 .. la_max; the honest gate scores
only d <= frontier) and --stop-at S (save checkpoint + params at S steps and exit with PAUSE_AT, for the registered
head check at 3e7). With --lookahead 0 and no --stop-at it is learner_w2_kv.py.

Original docstring: Cam Nov 15 ~05:50: the W2 LEARNER trainer and its evaluator (one step function for both, so training and the
registered evaluation see the same world).

World: the hunger-gated named-item world of w2/named_item.py (port_w2 / necessity_w2), item size 0.1, A_max 3000.
Agent (--learner):
  rec  = the harness RecAgent (port_w2's agent; with no extras this file reproduces port_w2 bit-exactly: check A3);
  ep   = w2/ep_agent.EpAgent: + the inborn episodic memory (S raw records per life, written at each bout close) with a
         learned read, + the hindsight head (trained only at the hearing step, weight --hindsight), --shared-tok option.
Demonstrator (--demonstrator, --demo-hearings K): on the first K hearings of a token in a life, a scripted parent
appears at the hearing place and walks to the named item (one step per step; it stays on it), visible as another
agent in the 7x7 view. (No young-seek reflex: following is learned, as in the toy.)
Policies (--policy): learner (PPO), follower (A1: the scripted true-code follower drives; with --head-only only the
head's loss trains), copyparent (A2: walks after the demonstrator).
Evaluation (--eval-necessity): the necessity lives / keys (world w keyed PRNGKey(seed*1000 + w), step keys
split(fold_in(key, 2), steps)), modes 0 true / 3 within-life shuffled code (a new code at every bout open) / 4 memory
wiped at every bout open; second half of life = bouts closing at age >= A_max / 2; head accuracy at the hearing step,
1st vs later hearings; reach by distance; mean lifespan; paid intake."""
import argparse, glob, json, os, sys, time
import numpy as np
import jax, jax.numpy as jnp
import flax.serialization
import optax
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from w2 import env  # noqa: E402
from w2.learn import Net  # noqa: E402
from w2.learnability import RecAgent  # noqa: E402
from w2.ep_agent import EpAgent  # noqa: E402
from w2.ep_agent_dev import EpAgentDev  # noqa: E402
from w2.worlds import world_kw  # noqa: E402
from w2.gae import gae  # noqa: E402
from w2 import offset_wide as OW  # noqa: E402
from w2 import offset_proj as OP  # noqa: E402
from w2 import named_item as NI  # noqa: E402
from w2.gate import HonestGate  # noqa: E402
from w2 import lookahead as LA  # noqa: E402
from w2 import relabel as RL  # noqa: E402
from w2 import lr_anneal as LRA  # noqa: E402
from w2.d4 import EpAgentDevD4, RecAgentD4  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import ckpt as _ck  # noqa: E402

EAT = env.EAT


def own_meal_mask(hear, closed, ate, dead):
    """(B, T) arrays. A hearing step is labelled only if its bout's next end within the sequence is the agent eating the
    item (closed & ate); an end by T_max or death, or no end within the sequence, leaves it unlabelled."""
    B_, T_ = hear.shape; cur = np.zeros(B_, bool); mk = np.zeros((B_, T_), bool)
    for t in range(T_ - 1, -1, -1):
        end = closed[:, t] | dead[:, t]; cur = np.where(end, ate[:, t] & closed[:, t], cur); mk[:, t] = hear[:, t] & cur
    return mk


DEMO_BOUTS = int(os.environ.get('DEMO_BOUTS', '16'))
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reinit-out", action="store_true"); ap.add_argument("--no-nav", action="store_true")
    ap.add_argument("--ent-bout", type=float, default=None); ap.add_argument("--ent-anneal", type=float, default=0.0)
    ap.add_argument("--navs", default="w2_out/nav_w13/*.msgpack"); ap.add_argument("--world", default="0.0013,8,0.001")
    ap.add_argument("--W", type=int, default=32); ap.add_argument("--N", type=int, default=4); ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--offset-proj", action="store_true", help="Cam Nov 21 ~21:25Z fallback (3): in-bout offset input off / max(9, ||off||_inf) (w2/offset_proj.py); bitwise = the /9 clip within 9 cells; D4-equivariant")
    ap.add_argument("--offset-wide", action="store_true", help="Cam Nov 17 L4: in-bout offset input clip(off, +-48) / 24 (w2/offset_wide.py) instead of clip(off / 9, +-1)")
    ap.add_argument("--steps", type=float, default=3e7); ap.add_argument("--oracle", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--minibatches", type=int, default=8); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d-max", type=int, default=24); ap.add_argument("--curve-every", type=int, default=20)
    ap.add_argument("--ckpt", default=""); ap.add_argument("--max-seconds", type=float, default=0); ap.add_argument("--save-params", default="")
    ap.add_argument("--item-size", type=float, default=0.1); ap.add_argument("--hunger-gate", action="store_true")
    ap.add_argument("--learner", default="rec", choices=["rec", "ep"]); ap.add_argument("--slots", type=int, default=128)
    ap.add_argument("--hindsight", type=float, default=0.0); ap.add_argument("--shared-tok", action="store_true")
    ap.add_argument("--gate", default="old", choices=["old", "honest"]); ap.add_argument("--parent-waits", action="store_true", help="Cam Nov 15 ~12:05: the scripted parent never gets more than 2 cells ahead of its young")
    ap.add_argument("--head-any-meal", action="store_true", help="Cam Dec 12 ~20:10Z item 2 (stage 2.0): the head label closes at the bout's NEXT MEAL OF ANY FOOD, as --mem-any-meal does: target = that meal's sector from the bout start (NI.sector_of), labelled iff the bout's next end is that meal (T_max / death / none in the sequence -> unlabelled). Needs --mem-any-meal; replaces --head-own-meal's called-item label; not with --head-relabel-token")
    ap.add_argument("--head-own-meal", action="store_true", help="Cam Nov 15 ~11:05: label the head only on bouts the agent ENDED BY EATING the item (own-experience hindsight, as in the toy); bouts closed by T_max / death or not closed within the chunk are unlabelled")
    ap.add_argument("--demonstrator", action="store_true"); ap.add_argument("--demo-hearings", type=int, default=1)
    ap.add_argument("--policy", default="learner", choices=["learner", "follower", "copyparent"]); ap.add_argument("--head-only", action="store_true")
    ap.add_argument("--init-params", default=""); ap.add_argument("--frontier0", type=float, default=1.0)
    ap.add_argument("--frontier-schedule", default="", help="Cam Nov 24 ~23:55Z TWIN-K2 (= port_w2's DEAF TWIN option): replay another run's frontier from its train JSON curve (latest logged value at or before the current step); the gate is off")
    ap.add_argument("--early-stop-frontier", type=float, default=0.0, help="stop (counted FAIL) if the frontier has not passed this by half the steps")
    ap.add_argument("--eval-necessity", default="", help="EVAL: comma list of modes (0,3,4) on the necessity keys; no training")
    ap.add_argument("--eval-W", type=int, default=32); ap.add_argument("--eval-steps", type=int, default=3000)
    ap.add_argument("--d-fixed", type=int, default=0); ap.add_argument("--eval-d-max", type=int, default=12)
    ap.add_argument("--out", required=True); spk_args(ap)
    ap.add_argument("--lookahead", type=float, default=0.0); ap.add_argument("--la-max", type=int, default=12); ap.add_argument("--stop-at", type=float, default=0.0)
    ap.add_argument("--mem-any-meal", action="store_true", help="Cam Dec 12 ~07:15Z stage 2.0: the hearing record closes at the FIRST meal of ANY food in the bout (w2/named_item.any_meal_write), else at T_max; default = the called-item close")
    ap.add_argument("--head-relabel-token", action="store_true", help="Cam/M Nov 16: cross-hearing relabel of the head (own record buffer only)")
    ap.add_argument("--d4-side", action="store_true", help="Cam Nov 18 (M card yes, stage 1): the D4-tied side path for the ep learner (w2/d4.py EpAgentDevD4; 8 GRU streams)")
    ap.add_argument("--lr-anneal", action="store_true", help="Cam Nov 17 ~19:10Z G2: LR linear lr -> --lr-end over --lr-anneal-len steps from max(--lr-anneal-after, the step the frontier first reaches --lr-anneal-frontier), then held (w2/lr_anneal.py); needs --target-kl")
    ap.add_argument("--ppo-diag", action="store_true", help="Cam Dec 12 ~00:45Z item 1a: per update log PPODIAG = in-bout policy entropy (rollout params), all-minibatch k3 KL (mean, median) and clipfrac (|ratio-1| > .2) of the post-update params on every 8th sequence of the batch (1/8; deterministic, no RNG; full batch cost +49%% per update); a separate jitted pass after the update (the update graph and the params are untouched)")
    ap.add_argument("--lr-end", type=float, default=3e-5); ap.add_argument("--lr-anneal-after", type=float, default=5e7); ap.add_argument("--lr-anneal-len", type=float, default=5e7)
    ap.add_argument("--lr-anneal-frontier", type=float, default=24.0, help="the frontier that triggers t24 (24; lowered only in the G2 checks)")
    ap.add_argument("--lr-anneal-stop", action="store_true", help="G2 learner run length: end the run (normally, as at --steps) at the anneal start + --lr-anneal-len; --steps is the cap")
    ap.add_argument("--early-stop-step", type=float, default=0.0, help="the step for --early-stop-frontier (default --steps / 2; set 5e7 when --steps is the 1.5e8 cap)")
    ap.add_argument("--target-kl", type=float, default=None, help="Cam Nov 17 ~16:40Z E1: before applying each minibatch step, the k3 approx KL of the POLICY (current vs rollout, that minibatch); if > this, skip the batch's remaining epochs / minibatches. Logs TKL lines")
    ap.add_argument("--tkl-synthetic-shift", type=float, default=0.0, help="E1 CHECK ONLY: subtract this from the batch's old log-probs (a synthetic high-KL batch)")
    ap.add_argument("--moves8", action="store_true", help="Cam Nov 17 ~13:00Z L2: 8-way movement (actions 6..9 = diagonal steps, a cardinal step's energy cost); prev-action columns 6..9 appended at x[126:130]; the parent stays 4-way")
    a = ap.parse_args()
    assert not a.head_any_meal or (a.mem_any_meal and a.learner == "ep" and not a.head_relabel_token), "--head-any-meal needs --mem-any-meal, --learner ep, no --head-relabel-token"
    assert not (a.offset_proj and a.offset_wide), '--offset-proj and --offset-wide are exclusive'
    S = a.item_size; gated = a.hunger_gate; ep = a.learner == "ep"; KV = not os.environ.get("KV_OFF")
    cfg = env.Cfg(L=96, N=a.N, patch_sigma=1.0, reproduce=False, A_max=3000, moves8=a.moves8, **world_kw(a.world)); L, W, N, T = cfg.L, a.W, a.N, a.T
    nav = flax.serialization.from_bytes(Net().init(jax.random.PRNGKey(1), jnp.zeros((1, 100))), open(sorted(glob.glob(a.navs))[0], "rb").read())
    Dx = 100 + 11 + 6 + 1 + 8 + (4 if a.moves8 else 0); NA = 10 if a.moves8 else 6
    assert not (a.lr_anneal and a.target_kl is None), "--lr-anneal is applied through the target-KL update (G2: target-KL is standard)"
    assert not (a.moves8 and (not a.no_nav or a.policy != "learner")), "--moves8: learner policy with --no-nav only"
    assert not (a.d4_side and not ep and not a.no_nav), '--d4-side in rl2: the ep learner, or rec with --no-nav (TWIN-K2: port_w2\'s RecAgentD4)'
    HG = 128 * (8 if a.d4_side else 1)
    if ep:
        rnet = (EpAgentDevD4 if a.d4_side else EpAgentDev)(S=a.slots, use_hind=a.hindsight > 0, shared_tok=a.shared_tok, n_act=NA); Hd = HG + a.slots * 11 + 1   # same params as EpAgent
    else:
        rnet = RecAgentD4(128, n_act=NA) if a.d4_side else RecAgent(128, n_act=NA); Hd = HG   # rec + --d4-side = port_w2's twin agent (hidden 8 x 128)
    rp = rnet.init(jax.random.PRNGKey(a.seed), jnp.zeros((Hd,)), jnp.zeros((Dx,)))
    pp = {k: dict(v) for k, v in rp["params"].items()}
    for k in ("Dense_0", "Dense_1", "Dense_2", "Dense_3"):
        if a.no_nav or (a.reinit_out and k == "Dense_2"):              # (b') / (a'): keep the fresh init
            continue
        pp[k] = dict(nav["params"][k])
    p = {"params": pp}
    if a.init_params:
        p = flax.serialization.from_bytes(p, open(a.init_params, "rb").read())
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(a.lr)); ost = opt.init(p)
    H = cfg.E_set - S; K = a.demo_hearings; HALF = cfg.A_max // 2

    def drive(E):
        return jnp.abs(cfg.E_set - E) ** cfg.drive_n

    def dfn_of(dfront):
        if a.dset:
            ds = jnp.asarray([float(x_) for x_ in a.dset.split(',')]); return lambda k: ds[jax.random.randint(k, (N,), 0, len(ds))]
        if a.d_fixed:
            return lambda k: jnp.full((N,), float(a.d_fixed))
        if a.eval_necessity:                                                # the necessity check's own sampler (same lives / keys)
            return lambda k: jax.random.randint(k, (N,), 1, a.eval_d_max + 1).astype(jnp.float32)
        return LA.sampler(dfront, N, a.lookahead, a.la_max)                # uniform{1..frontier} (+ lookahead bouts with p)

    def draw(kk, lsp, it):
        return jax.random.categorical(kk, lsp[cell_of(it['pos'], it['start'], L)][:, None, :], axis=-1, shape=(N, 1 if _AUD[0] else 8)) * jnp.ones((1, 8), jnp.int32)

    def world_reset(key, dfront, lsp):
        s = env.reset(cfg, key)
        item, opened = NI.open_bouts(NI.new_item(N), s, jax.random.fold_in(key, 1), dfn_of(dfront), L, (s.energy < H) if gated else jnp.ones(N, bool))
        code = draw(jax.random.fold_in(key, 3), lsp, item)
        tok = code[jnp.arange(N), item["sec"]]; oh = jax.nn.one_hot(tok, 8).astype(jnp.int32) * opened[:, None]
        dem_on = opened & a.demonstrator & (DEMO_BOUTS > 0)
        return dict(s=s, item=item, h=jnp.zeros((N, Hd)), pa=jnp.zeros(N, jnp.int32), pr=jnp.zeros(N), code=code,
                    dem_pos=s.pos, dem_on=dem_on, hcnt=oh, gen=jnp.zeros(N, bool), recw=jnp.zeros(N, bool), lsp=lsp, lsp2=lsp, bR=jnp.zeros(N), bi=opened.astype(jnp.int32))

    def step(pp_, c, k, dfront, mode):
        s, item, h, pa, pr, code = c["s"], c["item"], c["h"], c["pa"], c["pr"], c["code"]
        k1, k2, k3, k4 = jax.random.split(k, 4); ar = jnp.arange(N)
        o = NI.observe(cfg, s, item)
        if a.demonstrator:
            o = NI.mark_demo(o, s, c["dem_pos"], c["dem_on"] & item["act"], L)
        x = jnp.concatenate([o, (OW.hear_wide if a.offset_wide else OP.hear_proj if a.offset_proj else NI.hear)(s, item, code, L), jax.nn.one_hot(pa, 6), pr[:, None], NI.oracle(item, a.oracle)], 1)
        if a.moves8:
            x = jnp.concatenate([x, jax.nn.one_hot(pa, 10)[:, 6:]], 1)
        h2, lg, v, aux = jax.vmap(lambda hh, xx: rnet.apply(pp_, hh, xx))(h, x)
        hl = aux[0] if ep else jnp.zeros((N, 8))
        samp = jax.random.categorical(k1, lg)
        if a.policy == "follower":
            act = NI.follower(s, item, L, samp)
        elif a.policy == "copyparent":
            act = NI.copy_parent(s, item, c["dem_pos"], c["dem_on"], L, samp)
        else:
            act = samp
        lp = jnp.take_along_axis(jax.nn.log_softmax(lg), act[:, None], 1)[:, 0]
        item = dict(item, sat=item["sat"] | (item["act"] & (s.energy >= H)))  # no longer a hungry bout once E reached H
        tok_now = code[ar, item["sec"]]; hear_now = item["act"] & (item["t"] == 0)
        first_hear = hear_now & (c["hcnt"][ar, tok_now] <= 1)
        on_item = item["act"] & jnp.all(s.pos == item["pos"], -1) & (act == EAT)
        E0 = s.energy; s2, _, info = env.step(cfg, s, act, k2)
        E1 = jnp.clip(s2.energy + S * on_item * s2.alive, 0.0, 1.0); s2 = s2._replace(energy=E1)
        r = 20.0 * (drive(E0) - drive(E1))
        gain = cfg.eff * info["take"] + S * on_item; pd = NI.paid(E0, gain, cfg.E_set)
        dead = ~s2.alive; age_close = s2.age
        s3 = s2._replace(energy=jnp.where(dead, cfg.E0, s2.energy), age=jnp.where(dead, 0, s2.age), alive=jnp.ones(N, bool))
        item2, closed, opened = NI.close_and_open(item, on_item, dead, s3, k3, dfn_of(dfront), L, gated, H)
        if a.mem_any_meal:
            wflag, wate, recw2 = NI.any_meal_write(item["act"], c["recw"], on_item, info["take"] > 0, closed, dead)
        else:
            wflag, wate, recw2 = closed & ~dead, on_item, c["recw"]
        if ep:                                                              # the inborn write: one raw record per closed bout
            wslot = h2[:, HG + a.slots * 11].astype(jnp.int32) % a.slots
            disp = NI.torus(s3.pos - item["start"], L).astype(jnp.float32)
            wrec = jnp.concatenate([jax.nn.one_hot(tok_now, 8), disp / 24.0, wate[:, None].astype(jnp.float32)], 1)
            h2 = NI.mem_write(h2, HG, a.slots, 11, wflag, tok_now, disp, wate)
        else:
            wslot = jnp.zeros(N, jnp.int32); wrec = jnp.zeros((N, 11))
        ncode = jax.vmap(lambda kk: jax.random.permutation(kk, 8))(jax.random.split(k4, N))
        rc0 = draw(jax.random.fold_in(k4, 7), c['lsp'], item2); rc1 = draw(jax.random.fold_in(k4, 8), c['lsp2'], item2)
        rc_ = jnp.where((s3.age >= HALF)[:, None], rc1, rc0) if mode == 5 else rc0
        code2 = jnp.where(opened[:, None], rc_, code); h3 = jnp.where(dead[:, None], 0.0, h2)
        if mode == 3:                                                       # within-life shuffled code: a new code at every bout open
            rc = jax.vmap(lambda kk: jax.random.permutation(kk, 8))(jax.random.split(jax.random.fold_in(k4, 7), N))
            code2 = jnp.where(opened[:, None], rc, code2)
        if mode == 4 and ep:                                                # memory wiped at every bout open
            h3 = h3.at[:, HG:].set(jnp.where(opened[:, None], 0.0, h3[:, HG:]))
        hcnt = jnp.where(dead[:, None], 0, c["hcnt"]); tok_new = code2[ar, item2["sec"]]
        hcnt = hcnt + (jax.nn.one_hot(tok_new, 8).astype(jnp.int32) * opened[:, None])
        dem_on = jnp.where(opened, a.demonstrator & (hcnt.sum(1) <= DEMO_BOUTS), c["dem_on"] & ~closed)
        dem_mv, _ = NI.step_toward(c["dem_pos"], item["pos"], L)
        if a.parent_waits:                                                  # the parent waits: never more than 2 cells (Chebyshev) ahead of its young
            dem_mv = jnp.where((jnp.abs(NI.torus(dem_mv - s3.pos, L)).max(-1) <= 2)[:, None], dem_mv, c["dem_pos"])
            # Cam Nov 15 ~13:30: and it steps BACK toward the young when the young is more than 2 cells away
            back, _ = NI.step_toward(c["dem_pos"], s3.pos, L)
            far = jnp.abs(NI.torus(c["dem_pos"] - s3.pos, L)).max(-1) > 2
            dem_mv = jnp.where(far[:, None], back, dem_mv)
        dem_pos = jnp.where(opened[:, None], s3.pos, jnp.where(c["dem_on"][:, None], dem_mv, c["dem_pos"]))
        gen_now = c["gen"] | (item["act"] & (info["take"] > 0))               # generic (world) food eaten during this bout
        gen2 = jnp.where(opened | closed, False, gen_now)
        bR = c['bR'] + jnp.where(item['act'], r, 0.0); bi2 = jnp.where(dead, 0, c['bi']) + opened
        c2 = dict(lsp=c['lsp'], lsp2=c['lsp2'], bR=jnp.where(item['act'] & ~closed, bR, 0.0), bi=bi2, s=s3, item=item2, h=h3, pa=act, pr=r, code=code2, dem_pos=dem_pos, dem_on=dem_on, hcnt=hcnt, gen=gen2, recw=recw2)
        info_ = dict(cell=cell_of(item['pos'], item['start'], L), bR=bR, cl=closed, tok=tok_now, bi=c['bi'], sat0=item['sat'], x=x, act=act, lp=lp, v=v, r=r, dead=dead.astype(jnp.float32), h=h, ate=on_item & ~dead, closed=closed & ~dead, gain=gain, pd=pd,
                     es=item["es"], d=item["d"], inb=item["act"], dem=c["dem_on"] & item["act"], hear=hear_now, first=first_hear, sec=item["sec"], hl=hl, age=age_close, alive=s.alive,
                     wflag=wflag, wslot=wslot, wrec=wrec, hung=closed & ~dead & ~item["sat"], hate=on_item & ~dead & ~item["sat"],
                     demstep=c["dem_on"] & item["act"], demfar=c["dem_on"] & item["act"] & (jnp.abs(NI.torus(c["dem_pos"] - s.pos, L)).max(-1) > 2), solw=wflag & wate, solwrong=wflag & wate & ~jnp.all(s3.pos == item["pos"], -1), cl_item=closed & on_item, cl_death=closed & dead, cl_tmax=closed & ~on_item & ~dead, gen=gen_now, **(dict(msec=NI.sector_of(NI.torus(s3.pos - item["start"], L))) if a.head_any_meal else {}))
        return c2, info_

    def rollout_world(pp_, c, key, dfront):
        return jax.lax.scan(lambda cc, kk: step(pp_, cc, kk, dfront, 0), c, jax.random.split(key, T))
    roll = jax.jit(jax.vmap(rollout_world, in_axes=(None, 0, 0, None)))

    def kv_masks(bt):
        """(T, S + T) validity of [start-of-sequence slots ; this sequence's written records] at each replay step t:
        the memory the rollout read at step t, rebuilt exactly from write times, slots and death resets."""
        S_ = a.slots; tt = jnp.arange(T)
        mem0 = bt["h0"][HG: HG + S_ * 11].reshape(S_, 11); filled0 = mem0[:, :8].sum(-1) > 0
        lastreset = jax.lax.cummax(jnp.where(bt["first"] > 0, tt, -1))                       # wipe before step t
        ef = bt["wflag"] > 0; es = bt["wslot"]
        Es = jax.nn.one_hot(es, S_) * ef[:, None]                                           # (T, S)
        C = jnp.cumsum(Es, 0) - Es                                                          # writes to slot s at steps < t
        old_ok = filled0[None, :] & (lastreset[:, None] < 0) & (C <= 0)
        same = (es[:, None] == es[None, :]) & ef[None, :]                                   # [e, e']
        later = (tt[None, :, None] > tt[None, None, :]) & (tt[None, :, None] < tt[:, None, None])   # [t, e', e]: e < e' < t
        sup = jnp.any(later & jnp.swapaxes(same, 0, 1)[None], 1)                            # [t, e] superseded before t
        ev_ok = ef[None, :] & (tt[None, :] < tt[:, None]) & (tt[None, :] >= lastreset[:, None]) & ~sup
        return mem0, jnp.concatenate([old_ok, ev_ok], 1)

    def seq_loss_kv(pp_, bt):
        mem0, valid = kv_masks(bt)
        K0, V0 = rnet.apply(pp_, mem0, method=type(rnet).kv); Ke, Ve = rnet.apply(pp_, bt["wrec"], method=type(rnet).kv)
        K = jnp.concatenate([K0, Ke], -2); V = jnp.concatenate([V0, Ve], -2)   # -2: the record axis (D4: (8, n, d))
        def body(hc, xa):
            xx, f, vm = xa; hc = jnp.where(f > 0, 0.0, hc)
            h2, lg, v, hl = rnet.apply(pp_, hc, xx, K, V, vm, method=type(rnet).step_kv); return h2, (lg, v, hl)
        _, (lg, v, hl) = jax.lax.scan(body, bt["h0"][:HG], (bt["x"], bt["first"], valid))
        return lg, v, hl

    def seq_loss(pp_, bt, with_kl=False):
        if ep and KV:
            lg, v, hl = seq_loss_kv(pp_, bt)
            return ppo_terms(lg, v, hl, bt, with_kl)
        return seq_loss_old(pp_, bt, with_kl)

    def seq_loss_old(pp_, bt, with_kl=False):
        def body(hc, xa):
            xx, f, hm = xa; hc = jnp.where(f > 0, 0.0, hc)
            hh = jnp.concatenate([hc, hm[HG:]]) if ep else hc               # the memory part is the world's (stored); the GRU part is replayed
            h2, lg, v, aux = rnet.apply(pp_, hh, xx); return h2[:HG], (lg, v, aux[0] if ep else jnp.zeros(8))
        _, (lg, v, hl) = jax.lax.scan(body, bt["h0"][:HG], (bt["x"], bt["first"], bt["hm"]))
        return ppo_terms(lg, v, hl, bt, with_kl)

    def ppo_terms(lg, v, hl, bt, with_kl=False):
        ls = jax.nn.log_softmax(lg); lp = jnp.take_along_axis(ls, bt["act"][:, None], 1)[:, 0]
        ratio = jnp.exp(jnp.clip(lp - bt["lp"], -20.0, 20.0)); adv = bt["adv"]
        pg = -jnp.minimum(ratio * adv, jnp.clip(ratio, 0.8, 1.2) * adv)
        ce = -jnp.take_along_axis(jax.nn.log_softmax(hl), bt["sec"][:, None], 1)[:, 0] * bt["hear"]
        hloss = a.hindsight * ce.sum() / jnp.maximum(bt["hear"].sum(), 1.0)
        if a.head_only:
            loss = hloss
        elif a.ent_bout is None:
            loss = (pg + 0.5 * (v - bt["ret"]) ** 2 + 0.01 * (jnp.exp(ls) * ls).sum(-1)).mean() + hloss
        else:
            ec = jnp.where(bt["x"][..., 108] > 0, bt["ecb"] if a.ent_anneal else a.ent_bout, 0.01)   # O-X / O-X': in-bout entropy coefficient
            loss = (pg + 0.5 * (v - bt["ret"]) ** 2 + ec * (jnp.exp(ls) * ls).sum(-1)).mean() + hloss
        if not with_kl:
            return loss
        d_ = lp - bt["lp"]                                                  # E1: k3 approx KL (policy only), params BEFORE this step
        return loss, jax.lax.stop_gradient(((jnp.exp(d_) - 1) - d_).mean())

    @jax.jit
    def upd(pp_, os_, bt):
        g = jax.grad(lambda q: jax.vmap(seq_loss, in_axes=(None, 0))(q, bt).mean())(pp_)
        u, os_ = opt.update(g, os_, pp_); return optax.apply_updates(pp_, u), os_

    @jax.jit
    def upd_kl(pp_, os_, bt):                                               # E1 (--target-kl only)
        (_, kl), g = jax.value_and_grad(lambda q: (lambda o: (o[0].mean(), o[1].mean()))(jax.vmap(lambda b_: seq_loss(q, b_, True))(bt)), has_aux=True)(pp_)
        u, os2 = opt.update(g, os_, pp_); return optax.apply_updates(pp_, u), os2, kl

    @jax.jit
    def upd_kl_sc(pp_, os_, bt, sc):                                        # G2 (--lr-anneal only): sc = lr_t / lr scales the Adam update
        (_, kl), g = jax.value_and_grad(lambda q: (lambda o: (o[0].mean(), o[1].mean()))(jax.vmap(lambda b_: seq_loss(q, b_, True))(bt)), has_aux=True)(pp_)
        u, os2 = opt.update(g, os_, pp_); u = jax.tree_util.tree_map(lambda x_: x_ * sc, u); return optax.apply_updates(pp_, u), os2, kl

    def seq_lg(pp_, bt):                                                    # --ppo-diag only: the policy logits of a replay (no loss)
        if ep and KV:
            return seq_loss_kv(pp_, bt)[0]
        def body(hc, xa):
            xx, f, hm = xa; hc = jnp.where(f > 0, 0.0, hc)
            hh = jnp.concatenate([hc, hm[HG:]]) if ep else hc
            h2, lg, v, aux = rnet.apply(pp_, hh, xx); return h2[:HG], lg
        return jax.lax.scan(body, bt["h0"][:HG], (bt["x"], bt["first"], bt["hm"]))[1]

    @jax.jit
    def ppo_diag(p0_, p1_, bt):                                             # p0_ = the rollout params, p1_ = after this update
        def one(b_):
            l0 = jax.nn.log_softmax(seq_lg(p0_, b_)); l1 = jax.nn.log_softmax(seq_lg(p1_, b_))
            d_ = jnp.take_along_axis(l1, b_["act"][:, None], 1)[:, 0] - b_["lp"]
            return -(jnp.exp(l0) * l0).sum(-1), (jnp.exp(d_) - 1) - d_, (jnp.abs(jnp.exp(jnp.clip(d_, -20.0, 20.0)) - 1) > 0.2).astype(jnp.float32), (b_["x"][..., 108] > 0).astype(jnp.float32)
        e_, k_, c_, ib_ = jax.vmap(one)(bt)
        return dict(ent_inbout=(e_ * ib_).sum() / jnp.maximum(ib_.sum(), 1.0), ent_all=e_.mean(), kl_mean=k_.mean(), kl_median=jnp.median(k_), clipfrac=c_.mean(), frac_inbout=ib_.mean())

    def lives(pp_, key, lsp, lsp2, mode):
        c = dict(world_reset(key, float(a.eval_d_max), lsp), lsp2=lsp2)
        def body(c, k):
            c2, f = step(pp_, c, k, float(a.eval_d_max), mode)
            return c2, {k_: f[k_] for k_ in ("cl", "sec", "tok", "ate", "dem", "hung", "hate", "age", "dead", "bR", "es", "bi", "cell", "d", "alive", "solw", "solwrong", "pd")}
        return jax.lax.scan(body, c, jax.random.split(jax.random.fold_in(key, 2), a.eval_steps))[1]
    spk_main(a, p, lives)


def spk_args(ap):
    ap.add_argument("--spk", default="learn", choices=["learn", "eval"]); ap.add_argument("--table", default="unif")
    ap.add_argument("--table2", default=""); ap.add_argument("--updates", type=int, default=400); ap.add_argument("--k-kin", type=float, default=0.5)
    ap.add_argument("--spk-lr", type=float, default=0.05); ap.add_argument("--spk-ent", type=float, default=0.003); ap.add_argument("--spk-seed", type=int, default=0)
    ap.add_argument("--train-mode", type=int, default=0); ap.add_argument("--ang", type=int, default=0); ap.add_argument("--dset", default=""); ap.add_argument("--audit", type=int, default=0); ap.add_argument("--permute-adv", type=int, default=0); ap.add_argument("--modes", default="0"); ap.add_argument("--VW", type=int, default=32); ap.add_argument("--resume", default=""); ap.add_argument("--chunk", type=int, default=10 ** 9)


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
    ax = (1, 2); return dict(hit=(c & np.asarray(f["hate"]).astype(bool)).sum(ax).tolist(), n=c.sum(ax).tolist(), food=np.asarray(f["pd"]).sum(ax).tolist(), alive=np.asarray(f["alive"]).sum(ax).tolist())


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


if __name__ == "__main__":
    main()
