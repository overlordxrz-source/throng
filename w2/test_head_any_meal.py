"""Unit tests for the stage-2.0 head label (Cam Dec 12 ~20:10Z item 2): named_item.sector_of + any_meal_head_label.
Run: python w2/test_head_any_meal.py. Bouts are driven through the real any_meal_write; four broken versions must each
fail at least one test."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, jax.numpy as jnp
from w2 import named_item as NI

L = 96


def bout(steps):
    """steps: dicts (hear, on, took, closed, dead, disp=(dx, dy)). Returns hear, ev, meal, on (1, T) and disp (T, 2), as the
    learner builds them: ev = record write | close | death; meal = write with ate 1."""
    recw = jnp.array([False]); H, E, M, O, D = [], [], [], [], []
    for st in steps:
        on, took, cl, dd = (jnp.array([bool(st.get(k, False))]) for k in ("on", "took", "closed", "dead"))
        w, m, recw = NI.any_meal_write(jnp.array([True]), recw, on, took, cl, dd)
        H.append(st.get("hear", False)); E.append(bool(w[0] | (cl[0] & ~dd[0]) | dd[0])); M.append(bool(w[0] & m[0])); O.append(bool(on[0])); D.append(st.get("disp", (0, 0)))
    return np.array([H]), np.array([E]), np.array([M]), np.array([O]), jnp.asarray(np.array(D))


def tests(sec_fn, lab_fn):
    r = {}
    k_, d_ = np.meshgrid(np.arange(8), np.arange(1, 25)); start = jnp.full((k_.size, 2), 40, jnp.int32)
    ang = jnp.asarray(k_.ravel()) * (jnp.pi / 4); dd_ = jnp.asarray(d_.ravel(), jnp.float32)
    ipos = (start + jnp.stack([jnp.round(dd_ * jnp.cos(ang)), jnp.round(dd_ * jnp.sin(ang))], -1).astype(jnp.int32)) % L   # = NI.place
    r["sector_inverts_place_all_k_d"] = bool((np.asarray(sec_fn(NI.torus(ipos - start, L))) == k_.ravel()).all())
    r["sector_zero_is_none"] = int(sec_fn(jnp.array([[0, 0]]))[0]) == -1
    r["sector_wraps_torus"] = int(sec_fn(NI.torus(jnp.array([[2, 40]]) - jnp.array([[94, 40]]), L))[0]) == 0

    def S(st):
        h, e, m, o, d = bout(st); return lab_fn(h, e, m, np.asarray(sec_fn(d))[None], o)
    mk, tg = S([{"hear": True}, {}, {"on": True, "closed": True, "disp": (5, 5)}]); r["item_meal_labelled_its_sector"] = mk[0, 0] and tg[0, 0] == 1
    mk, tg = S([{"hear": True}, {"took": True, "disp": (0, 3)}, {}, {"on": True, "closed": True, "disp": (5, 5)}]); r["snack_first_labels_snack"] = mk[0, 0] and tg[0, 0] == 2
    mk, tg = S([{"hear": True}, {"took": True, "disp": (-4, 0)}, {"closed": True, "disp": (-6, 0)}]); r["snack_then_timeout_labelled"] = mk[0, 0] and tg[0, 0] == 4
    mk, _ = S([{"hear": True}, {}, {"closed": True, "disp": (3, 0)}]); r["timeout_unlabelled"] = not mk[0, 0]
    mk, _ = S([{"hear": True}, {}, {"dead": True, "closed": True, "disp": (3, 0)}]); r["death_unlabelled"] = not mk[0, 0]
    mk, _ = S([{"hear": True}, {}, {}]); r["no_end_unlabelled"] = not mk[0, 0]
    mk, _ = S([{"hear": True, "took": True, "disp": (0, 0)}, {"on": True, "closed": True, "disp": (3, 0)}]); r["meal_at_start_unlabelled"] = not mk[0, 0]
    mk, tg = S([{"hear": True}, {"closed": True, "disp": (1, 0)}, {"hear": True}, {"took": True, "disp": (0, -2)}, {"closed": True}])
    r["two_bouts_separate"] = (not mk[0, 0]) and mk[0, 2] and tg[0, 2] == 6 and mk.sum() == 1   # first bout ends at T_max: unlabelled
    return r


real = lambda h, e, m, s, o: NI.any_meal_head_label(h, e, m, s)                                # noqa: E731
BROKEN = (("swap_xy", lambda d: NI.sector_of(d[..., ::-1]), real),                              # sector with x / y swapped
          ("zero_disp_gets_0", lambda d: jnp.maximum(NI.sector_of(d), 0), real),               # a meal at the bout start gets sector 0
          ("label_at_any_end", NI.sector_of, lambda h, e, m, s, o: NI.any_meal_head_label(h, e, e, s)),       # T_max / death ends labelled too
          ("called_item_only", NI.sector_of, lambda h, e, m, s, o: NI.any_meal_head_label(h, e, m & o, s)))   # world-food meals unlabelled (= the tie elsewhere)

if __name__ == "__main__":
    r = tests(NI.sector_of, real); bad = [k for k, v in r.items() if not v]
    print("\n".join(f"{'PASS' if v else 'FAIL'} {k}" for k, v in r.items())); nb = 0
    for nm, sf, lf in BROKEN:
        f = [k for k, v in tests(sf, lf).items() if not v]; nb += bool(f); print(f"broken {nm}: fails {f}")
    print(f"{len(r) - len(bad)}/{len(r)} PASS; broken versions failing >= 1 test: {nb}/{len(BROKEN)}")
