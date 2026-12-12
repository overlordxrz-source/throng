"""Unit tests for named_item.any_meal_write (Cam Dec 12 stage 2.0 memory close). Run: python w2/test_any_meal.py
Each test steps one agent through a bout; three broken versions must each fail at least one test."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax.numpy as jnp
from w2 import named_item as NI

B = lambda v: jnp.array([v])  # noqa: E731


def run(fn, steps):
    """steps: list of dicts (act, on_item, took, closed, dead). Returns [(write, meal)] per step."""
    recw = B(False); out = []
    for st in steps:
        w, m, recw = fn(B(st.get("act", True)), recw, B(st.get("on", False)), B(st.get("took", False)), B(st.get("closed", False)), B(st.get("dead", False)))
        out.append((bool(w[0]), bool(m[0])))
    return out


def tests(fn):
    r = {}
    r["timeout_no_meal"] = run(fn, [{}, {}, {"closed": True}]) == [(False, False), (False, False), (True, False)]
    r["item_first"] = run(fn, [{}, {"on": True, "closed": True}]) == [(False, False), (True, True)]
    r["snack_then_item_one_record"] = run(fn, [{"took": True}, {}, {"on": True, "closed": True}]) == [(True, True), (False, False), (False, False)]
    r["snack_then_timeout_one_record"] = run(fn, [{"took": True}, {"closed": True}]) == [(True, True), (False, False)]
    r["death_no_write"] = run(fn, [{}, {"dead": True, "closed": True}]) == [(False, False), (False, False)]
    r["snack_at_death_no_write"] = run(fn, [{"took": True, "dead": True, "closed": True}]) == [(False, False)]
    r["no_bout_no_write"] = run(fn, [{"act": False, "took": True}, {"act": False}]) == [(False, False), (False, False)]
    r["reset_after_close"] = run(fn, [{"took": True}, {"closed": True}, {"took": True}]) == [(True, True), (False, False), (True, True)]
    r["reset_after_death"] = run(fn, [{"took": True}, {"dead": True, "closed": True}, {"took": True}]) == [(True, True), (False, False), (True, True)]
    return r


def broken_no_once(a, recw, on, took, closed, dead):          # writes at every meal
    meal = a & (on | took) & ~dead; return meal | (closed & ~dead & ~recw), meal, (recw | meal) & ~closed & ~dead


def broken_no_reset(a, recw, on, took, closed, dead):         # recw never cleared at close
    meal = a & ~recw & (on | took) & ~dead; return meal | (closed & ~dead & ~recw), meal, (recw | meal) & ~dead


def broken_item_only(a, recw, on, took, closed, dead):        # ignores world food (= the called-item close)
    meal = a & ~recw & on & ~dead; return meal | (closed & ~dead & ~recw), meal, (recw | meal) & ~closed & ~dead


if __name__ == "__main__":
    good = tests(NI.any_meal_write); print("any_meal_write:", sum(good.values()), "/", len(good), {k: v for k, v in good.items() if not v} or "")
    ok = all(good.values())
    for nm, fn in (("no_once", broken_no_once), ("no_reset", broken_no_reset), ("item_only", broken_item_only)):
        r = tests(fn); fails = [k for k, v in r.items() if not v]; print(f"broken {nm}: fails {fails}"); ok &= bool(fails)
    print("ALL PASS" if ok else "FAILURE"); sys.exit(0 if ok else 1)
