"""Cam Dec 11 check a: nd reach on the bar's population (Modal's own 24k eval, mode 0, d12, the v3 _nd keys) at 8e7 / 9e7 / 1e8,
split by orbit (cardinal sectors 0,2,4,6 / diagonal 1,3,5,7; bout-weighted). The nd class = solved-right + solved-wrong +
failed-only; on S12 / S11 the last two are <= 2% of nd bouts (bar_pop), so orbit nd reach ~ solved-right by orbit.
Usage: trend_orbit.py DIR S [S ...]   (DIR/s<S>/v3_s<S>_<K>e7_d12_24k.json)"""
import sys, json, numpy as np
D = sys.argv[1]; out = {}
for S in sys.argv[2:]:
    for K in (8, 9, 10):
        try:
            m = json.load(open(f"{D}/s{S}/v3_s{S}_{K}e7_d12_24k.json"))["modes"]["0"]
        except FileNotFoundError:
            continue
        r = np.array(m["hungry_reach_2nd_half_nd_bysec"]); n = np.array(m["hungry_bouts_2nd_half_nd_bysec"])
        o = lambda ix: round(float((r[ix] * n[ix]).sum() / n[ix].sum()), 4)  # noqa: E731
        out[f"s{S}_{K}e7"] = dict(nd=round(m["hungry_reach_2nd_half_nd"], 4), nd_card=o([0, 2, 4, 6]), nd_diag=o([1, 3, 5, 7]), n=int(n.sum()))
print(json.dumps(out, indent=1))
