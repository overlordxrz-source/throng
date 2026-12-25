"""SPK-1 verdict by the rules registered Dec 25 (protocol entry 'SPK-1 REGISTERED BEFORE ITS FIRST UPDATE'). Written before any final table
exists, but after the 60 random tables were complete and after L1's training curve to update 100 (.575) had been seen.
Code review Dec 25: refuses unfinished tables; YOUNG GAIN pass rule fixed as 2 of 3 with USED; top-word reach printed."""
import json, os, sys, numpy as np
P = os.path.dirname(os.path.abspath(__file__)); J = lambda f: json.load(open(f"{P}/{f}"))["rows"]  # noqa: E731
ref = J("g_s13.json") + J("base_a.json") + J("base_b.json"); main = J(sys.argv[1] if len(sys.argv) > 1 else "score_main.json")
rnd = [r["nd"] for r in ref if r["table"].startswith("rand:")]; perm = [r["nd"] for r in ref if r["table"].startswith("perm:")]; unif = [r for r in ref if r["table"] == "unif"][0]
assert len(rnd) == 60 and len(perm) == 3; p95 = float(np.percentile(rnd, 95)); c9 = .9 * float(np.mean(perm))
FUTILE = []
for n in ("L1", "D1", "L2", "L3"):                                      # only FINAL tables are scored
    z = np.load(f"{P}/{n}.npz", allow_pickle=True); u, H = int(z["u"]), list(z["hist"]); assert [h["u"] for h in H] == list(range(u)), f"{n}: broken history"
    w = H[380:400]; nd4 = sum(h["nd"] * h["n"] for h in w) / max(sum(h["n"] for h in w), 1)
    assert u == 600 or (n != "D1" and u == 400 and nd4 <= .20), f"{n}: not final (u {u})"
    prov = json.load(open(f"{P}/provenance.json"))[n]; assert (prov["seed"], prov["mode"], prov["trainer"]) == ({"D1": 1}.get(n, int(n[1])), 4 if n == "D1" else 0, "088ecb9e"), f"{n}: wrong seed / mode / trainer"
    if u == 400:
        FUTILE.append(n)
get = lambda n, m: [r for r in main if os.path.basename(r["table"]) == n + ".npz" and r["mode"] == m][0]  # noqa: E731


def boot(a, b, num, den, B=10000):
    """Paired bootstrap over the 32 worlds (same keys) of ratio(a) - ratio(b): point, 2.5%, 97.5%."""
    g = np.random.default_rng(0); i = g.integers(0, 32, (B, 32)); f = lambda r, k: np.asarray(r["by_world"][k], float)  # noqa: E731
    d = lambda ix: f(a, num)[ix].sum(-1) / f(a, den)[ix].sum(-1) - f(b, num)[ix].sum(-1) / f(b, den)[ix].sum(-1)  # noqa: E731
    x = d(i); return float(d(np.arange(32))), float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def life_boot(a, b, B=10000):
    """Mean life = living steps / lives (4 starting lives per world + early deaths), as in summary(); paired over worlds."""
    g = np.random.default_rng(0); i = g.integers(0, 32, (B, 32)); w = lambda r, k: np.asarray(r["by_world"][k], float)  # noqa: E731
    f = lambda r, ix: w(r, "alive")[ix].sum(-1) / (4 + w(r, "early")[ix]).sum(-1); x = f(a, i) - f(b, i); o = np.arange(32)  # noqa: E731
    assert abs(f(a, o) - a["life"]) < 1e-6 and abs(f(b, o) - b["life"]) < 1e-6
    return float(f(a, o) - f(b, o)), float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


by = lambda t: [r for r in main if r["table"] == t and r["mode"] == 0][0]  # noqa: E731
for t in ("unif", "perm:0"):
    r0 = [r for r in ref if r["table"] == t][0]; assert (by(t)["nd"], by(t)["n"], by(t)["life"]) == (r0["nd"], r0["n"], r0["life"]), f"{t}: the scoring build does not reproduce the frozen build"
unif = by("unif")
print(f"bars: EMERGES > {p95:.4f}  COMPLETE >= {c9:.4f}  uniform nd {unif['nd']:.3f} life {unif['life']:.0f}")
D = get("D1", 0); print(f"D1 (deaf-trained) nd {D['nd']:.3f} (percentile {100 * np.mean(np.array(rnd) < D['nd']):.0f} of the random tables) n {D['n']} mi_words {D['mi_words']} life {D['life']:.0f}")
top = {os.path.basename(r["table"])[:2]: r["nd"] for r in J("score_top.json")}
cnt = dict(SHAPED=0, EMERGES=0, COMPLETE=0, YOUNG_GAIN=0); used = {}
for n in ("L1", "L2", "L3"):
    r, s = get(n, 0), get(n, 3); sh = boot(r, D, "hit", "n"); v = dict(SHAPED=sh[1] > 0, EMERGES=r["nd"] > p95, COMPLETE=r["nd"] >= c9, YOUNG_GAIN=life_boot(r, unif)[1] > 0); drop = 1 - s["nd"] / r["nd"]; used[n] = drop >= .30
    for k in cnt:
        cnt[k] += bool(v[k] and used[n] and n not in FUTILE)
    print(f"{n} nd {r['nd']:.3f} n {r['n']} mi {r['mi_words'][0]:.2f} words {r['mi_words'][1]} top-word nd {top[n]:.3f} | minus D1 {sh[0]:+.3f} [{sh[1]:+.3f},{sh[2]:+.3f}] | {v} | shuffled {s['nd']:.3f} drop {drop:.0%} USED {used[n]} | "
          f"life {r['life']:.0f} minus uniform {'%+.0f [%+.0f,%+.0f]' % life_boot(r, unif)} | food/life {r['food'] * r['life'] / 1000:.2f} vs {unif['food'] * unif['life'] / 1000:.2f}")
print("VERDICT (2 of 3, each seed counted only if USED):", {k: f"{c}/3 {'YES' if c >= 2 else 'NO'}" for k, c in cnt.items()})
