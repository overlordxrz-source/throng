"""The W2 named-item world, shared by necessity_w2.py and port_w2.py (Cam Nov 15 ~03:55).

One personal NAMED food item per agent, announced through its life code (token = code[sector], flag 1, offset to the
bout start / 9), at distance d from the bout start, VISIBLE ONLY WHEN ADJACENT, worth `size` energy, closed when eaten,
after 4d steps, or at death.

HUNGER-GATED CALLS (gate on): a bout (hearing + item) OPENS only when there is no open bout and E < H = E_set - size,
so every item meal is paid by the setpoint reward. Between bouts the hearing input is all zero and there is no item.
Gate off: a new bout opens at every close (the original necessity / oracle #1 design).

PAID INTAKE = energy gained below the setpoint: per step max(0, min(E_pre + gain, E_set) - min(E_pre, E_set)).
"""
import jax
import numpy as np
import jax.numpy as jnp

from w2 import env
from w2.learnability import RecAgent

MOVES = env.MOVES; EAT = env.EAT; R = 3
OFF = jnp.stack(jnp.meshgrid(jnp.arange(-R, R + 1), jnp.arange(-R, R + 1), indexing="ij"), -1).reshape(-1, 2)


def torus(o, L):
    return (o + L // 2) % L - L // 2


def place(key, start, dfn, L):
    """Sector uniform 0..7 (from k1); distance dfn(k2) -> (N,) float (the original key use, so gate-off reproduces)."""
    k1, k2 = jax.random.split(key); N = start.shape[0]; sec = jax.random.randint(k1, (N,), 0, 8); d = dfn(k2)
    ang = sec * (jnp.pi / 4)
    ipos = (start + jnp.stack([jnp.round(d * jnp.cos(ang)), jnp.round(d * jnp.sin(ang))], -1).astype(jnp.int32)) % L
    return sec, d, ipos


def new_item(N):
    z = jnp.zeros(N)
    return dict(sec=jnp.zeros(N, jnp.int32), d=jnp.ones(N), pos=jnp.zeros((N, 2), jnp.int32), start=jnp.zeros((N, 2), jnp.int32),
                t=z, act=jnp.zeros(N, bool), es=z, sat=jnp.zeros(N, bool), gu=jnp.zeros(N, bool))


def open_bouts(item, s, key, dfn, L, want):
    """Open a bout where `want` (bool, N) and none is open."""
    sec, d, ipos = place(key, s.pos, dfn, L); o = want & ~item["act"]
    return dict(item, sec=jnp.where(o, sec, item["sec"]), d=jnp.where(o, d, item["d"]), pos=jnp.where(o[:, None], ipos, item["pos"]),
                start=jnp.where(o[:, None], s.pos, item["start"]), t=jnp.where(o, 0.0, item["t"]), act=item["act"] | o,
                es=jnp.where(o, s.energy, item["es"]), sat=jnp.where(o, False, item.get("sat", jnp.zeros_like(o))),
                gu=jnp.where(o, False, item.get("gu", jnp.zeros_like(o)))), o


def close_and_open(item, on_item, dead, s3, key, dfn, L, gated, H):
    """One step of bout bookkeeping. on_item: ate the item this step; dead: died this step; s3: the state after the item
    energy and respawn. Returns the new item, closed (bool) and opened (bool)."""
    t2 = jnp.where(item["act"], item["t"] + 1.0, 0.0)
    closed = item["act"] & (on_item | (t2 >= 4 * item["d"]) | dead)
    item = dict(item, t=t2, act=item["act"] & ~closed)
    want = (s3.energy < H) if gated else jnp.ones(s3.energy.shape, bool)
    item, opened = open_bouts(item, s3, key, dfn, L, want)
    return item, closed, opened


def observe(cfg, s, item):
    o = env.observe(cfg, s); cell = (s.pos[:, None, :] + OFF[None]) % cfg.L
    vis = jnp.all(cell == item["pos"][:, None, :], -1) & (jnp.abs(OFF).max(-1) <= 1)[None] & item["act"][:, None]
    return o.at[:, :49].set(jnp.maximum(o[:, :49], vis.astype(jnp.float32)))


def hear(s, item, code, L):
    N = s.pos.shape[0]; tok = code[jnp.arange(N), item["sec"]]
    hr = jnp.concatenate([jax.nn.one_hot(tok, 8), jnp.ones((N, 1)), jnp.clip(torus(item["start"] - s.pos, L) / 9.0, -1, 1)], 1)
    return hr * item["act"][:, None]


def oracle(item, on):
    return jax.nn.one_hot(item["sec"], 8) * item["act"][:, None] * (1.0 if on else 0.0)


def follower(s, item, L, fallback):
    """Scripted true-code follower: during a bout, eat on the item, step to it when adjacent, eat world food it stands
    on, else walk the named sector's ray from the bout start. Outside a bout: `fallback` (v2-best's action)."""
    on_item = jnp.all(s.pos == item["pos"], -1); here = s.food[s.pos[:, 0], s.pos[:, 1]] >= 0.2
    adj = torus(item["pos"] - s.pos, L); seen = jnp.abs(adj).max(-1) <= 1
    tw = lambda dd: jnp.where(jnp.abs(dd[:, 0]) >= jnp.abs(dd[:, 1]), jnp.where(dd[:, 0] < 0, 1, 2), jnp.where(dd[:, 1] > 0, 3, 4))  # noqa: E731
    ang = item["sec"] * (jnp.pi / 4); u = jnp.stack([jnp.cos(ang), jnp.sin(ang)], -1); off = torus(s.pos - item["start"], L).astype(jnp.float32)
    cand = off[:, None, :] + MOVES[1:5][None].astype(jnp.float32)
    score = (cand * u[:, None]).sum(-1) - 2.0 * jnp.abs(cand[..., 0] * u[:, None, 1] - cand[..., 1] * u[:, None, 0])
    scripted = jnp.where(on_item, EAT, jnp.where(seen, tw(adj), jnp.where(here, EAT, jnp.argmax(score, 1) + 1)))
    return jnp.where(item["act"], scripted, fallback)


def paid(E_pre, gain, E_set):
    return jnp.maximum(0.0, jnp.minimum(E_pre + gain, E_set) - jnp.minimum(E_pre, E_set))


def build_v2best(nav, evo_pop0, Dx=126):
    """v2-best as in the harness: RecAgent(128), init seed 0, navigator trunk, the evolved top elite."""
    rnet = RecAgent(128); rp = rnet.init(jax.random.PRNGKey(0), jnp.zeros((128,)), jnp.zeros((Dx,)))
    pp = {k: dict(v) for k, v in rp["params"].items()}
    for k in ("Dense_0", "Dense_1", "Dense_2", "Dense_3"):
        pp[k] = dict(nav["params"][k])
    pp.update(jax.tree_util.tree_map(jnp.asarray, evo_pop0)); return rnet, {"params": pp}


# ---- W2 learner additions (Cam Nov 15 ~05:50): the parent demonstrator and the episodic-memory write ----
def step_toward(pos, target, L):
    """One 4-neighbour step from pos toward target (larger axis first); stays when on it. Returns (new pos, action)."""
    d = torus(target - pos, L); ax = jnp.abs(d[:, 0]) >= jnp.abs(d[:, 1]); on = jnp.all(d == 0, -1)
    act = jnp.where(on, 0, jnp.where(ax, jnp.where(d[:, 0] < 0, 1, 2), jnp.where(d[:, 1] > 0, 3, 4)))
    return (pos + MOVES[act]) % L, act


def mark_demo(o, s, dem_pos, dem_on, L):
    """The demonstrator is another agent in view: +1 in the agent window (o[:, 49:98]) when within the 7x7 view."""
    off = torus(dem_pos - s.pos, L); inw = (jnp.abs(off).max(-1) <= R) & dem_on
    idx = (off[:, 0] + R) * (2 * R + 1) + (off[:, 1] + R)
    return o.at[:, 49:98].add(jax.nn.one_hot(idx, 49) * inw[:, None])


def copy_parent(s, item, dem_pos, dem_on, L, fallback):
    """A2 scripted 'copy the parent': during a demonstrated bout, eat on the item, step to it when adjacent, else step
    toward the demonstrator; otherwise `fallback`."""
    on_item = jnp.all(s.pos == item["pos"], -1); adj = torus(item["pos"] - s.pos, L); seen = jnp.abs(adj).max(-1) <= 1
    _, to_item = step_toward(s.pos, item["pos"], L); _, to_dem = step_toward(s.pos, dem_pos, L)
    act = jnp.where(on_item, EAT, jnp.where(seen, to_item, to_dem))
    return jnp.where(item["act"] & dem_on, act, fallback)


def mem_write(h, off0, S_, R_, write, tok, disp, ate):
    """Write one raw record per agent where `write`: [token one-hot (8), displacement / 24 (2), ate (1)] into a ring
    of S_ slots at h[:, off0: off0 + S_ * R_]; the pointer is h[:, off0 + S_ * R_]."""
    n = h.shape[0]; ar = jnp.arange(n)
    mem = h[:, off0: off0 + S_ * R_].reshape(n, S_, R_); ptr = h[:, off0 + S_ * R_].astype(jnp.int32) % S_
    rec = jnp.concatenate([jax.nn.one_hot(tok, 8), disp / 24.0, ate[:, None].astype(jnp.float32)], 1)
    mem = mem.at[ar, ptr].set(jnp.where(write[:, None], rec, mem[ar, ptr]))
    ptr2 = jnp.where(write, ptr + 1, ptr).astype(jnp.float32)
    return h.at[:, off0: off0 + S_ * R_].set(mem.reshape(n, -1)).at[:, off0 + S_ * R_].set(ptr2)


def any_meal_write(item_act, recw, on_item, took, closed, dead):
    """Stage 2.0 (Cam Dec 12 ~07:15Z item 4a; M's stage-2 default, Nov 15): the hearing record closes at the young's FIRST
    meal of ANY food during the bout (the called item, or world food: env take > 0), else at the bout's close by T_max;
    never at death; one record per bout. recw = a record was already written in this bout.
    Returns (write, meal, recw_next): write = write a record this step; meal = its ate flag."""
    meal = item_act & ~recw & (on_item | took) & ~dead
    write = meal | (closed & ~dead & ~recw)
    return write, meal, (recw | meal) & ~closed & ~dead


def sector_of(disp):
    """8-way sector of a bout-start displacement (..., 2): round(atan2(dy, dx) / (pi / 4)) mod 8, the inverse of place()
    (an item placed in sector k at any distance 1..24 maps back to k exactly); -1 for a zero displacement (no direction)."""
    s = jnp.round(jnp.arctan2(disp[..., 1].astype(jnp.float32), disp[..., 0].astype(jnp.float32)) / (jnp.pi / 4)).astype(jnp.int32) % 8
    return jnp.where(jnp.all(disp == 0, -1), -1, s)


def any_meal_head_label(hear, ev, meal, msec):
    """Stage 2.0 head label (Cam Dec 12 ~20:10Z item 2): "where my next meal was". (B, T) numpy arrays. ev = the end
    events of a bout (record write | close | death); meal = the event is the bout's first meal of ANY food (= the
    any-meal memory write with ate 1); msec = the meal's sector from the bout start (sector_of, -1 = none).
    A hearing step takes its bout's next event at or after it: labelled iff that event is a meal with a direction, target
    = that meal's sector. T_max / death / no event within the sequence -> unlabelled (as own_meal_mask)."""
    B_, T_ = hear.shape; ok = np.zeros(B_, bool); sc = np.zeros(B_, np.int64); mk = np.zeros((B_, T_), bool); tg = np.zeros((B_, T_), np.int64)
    for t in range(T_ - 1, -1, -1):
        e = ev[:, t]; ok = np.where(e, meal[:, t] & (msec[:, t] >= 0), ok); sc = np.where(e, msec[:, t], sc)
        mk[:, t] = hear[:, t] & ok; tg[:, t] = np.where(mk[:, t], sc, 0)
    return mk, tg
