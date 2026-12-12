"""Cam Dec 12 item 1b readout: R0 replay vs S12's original log (TKL from it 9766), PPODIAG trends per arm (first / last
200 updates, per leg), and the eval table (nd, cardinal, diagonal at 9e7 / 1e8) next to S12's original. Usage: rescue_read.py DIR S12LOG F3K2DIR"""
import sys, json, numpy as np
D, S12, F = sys.argv[1:4]
orig = []; on = False
for l in open(S12):
    if l.startswith("PAUSE_AT 80,003,072"): on = True
    elif on and l.startswith("TKL "): orig.append(json.loads(l[4:]))
o = {x["it"]: x for x in orig}
for A in ("R0", "R1"):
    T = [json.loads(l[4:]) for l in open(f"{D}/{A}/r.log") if l.startswith("TKL ")]
    P = [json.loads(l[8:]) for l in open(f"{D}/{A}/r.log") if l.startswith("PPODIAG ")]
    seen = {}; Tu = [seen.setdefault(x["it"], x) for x in T if x["it"] not in seen]          # chunk restarts may replay its
    print(f"== {A}: TKL {len(T)} (unique its {len(Tu)}), PPODIAG {len(P)}")
    if A == "R0":
        same = 0
        for x in Tu:
            y = o.get(x["it"])
            if y and x["mb_done"] == y["mb_done"] and abs(x["dparam"] - y["dparam"]) < 1e-3 * y["dparam"]: same += 1
            else: break
        print("  replay: first", same, "its identical to S12's original (mb_done, dparam to 1e-3); first 3 R0 vs S12:",
              [(x["mb_done"], round(x["dparam"], 1)) for x in Tu[:3]], [(o[x["it"]]["mb_done"], round(o[x["it"]]["dparam"], 1)) for x in Tu[:3]])
    for nm, seg in (("first200", P[:200]), ("leg9 last200", [p for p in P if p["it"] < 10987][-200:]), ("last200", P[-200:])):
        print(f"  {nm:13s}", {k: round(float(np.mean([p[k] for p in seg])), 4) for k in ("ent_inbout", "ent_all", "kl_mean", "kl_median", "clipfrac")})
    cut = lambda R: round(1 - sum(x["mb_done"] for x in R) / sum(x["mb_total"] for x in R), 3)  # noqa: E731
    print("  cut fraction leg9 / leg10:", cut([x for x in Tu if x["it"] < 10987]), cut([x for x in Tu if x["it"] >= 10987]))
print("== S12 original cut leg9 / leg10:", round(1 - sum(x["mb_done"] for x in orig if x["it"] < 10987) / sum(x["mb_total"] for x in orig if x["it"] < 10987), 3),
      round(1 - sum(x["mb_done"] for x in orig if x["it"] >= 10987) / sum(x["mb_total"] for x in orig if x["it"] >= 10987), 3))
def row(f):
    m = json.load(open(f))["modes"]["0"]; r = np.array(m["hungry_reach_2nd_half_nd_bysec"]); n = np.array(m["hungry_bouts_2nd_half_nd_bysec"])
    o_ = lambda ix: round(float((r[ix] * n[ix]).sum() / n[ix].sum()), 3)  # noqa: E731
    return f"nd {m['hungry_reach_2nd_half_nd']:.4f} card {o_([0,2,4,6])} diag {o_([1,3,5,7])} n {int(n.sum())}"
for K in (9, 10):
    print(f"{K}e7  S12 {row(f'{F}/s12/v3_s12_{K}e7_d12_24k.json')} | R0 {row(f'{D}/R0/r_{K}e7_d12_24k.json')} | R1 {row(f'{D}/R1/r_{K}e7_d12_24k.json')}")
print("control: S12 original 9e7 re-evaluated in R0's container", round(json.load(open(f"{D}/R0/ctl_s12_9e7_d12_24k.json"))["modes"]["0"]["hungry_reach_2nd_half_nd"], 4))
