"""Cam Dec 13 stop-A item a/b, training side: labelled hearings per 100k training steps by 1e7 window.
S13 (F3-K2, relabel on): CURVE n_labels = the labels of the one update logged every 20 updates (sampled mean).
S14 (s20 all-stripped, --head-any-meal): HEADLBL per update (all updates); the CURVE sample is printed as a check.
8192 training steps per update (checked from the CURVE step deltas). The logs do not split first / later hearings
or d, so this counts ALL labelled hearings; the memory-only split comes from the eval trajectories (stopA_measures.py).
Usage: python train_yield.py S13_LOG S14_LOG
"""
import json
import sys

SPU = 8192
rd = lambda f, p: [json.loads(l[len(p):]) for l in open(f) if l.startswith(p)]  # noqa: E731
c13, c14, h14 = rd(sys.argv[1], "CURVE "), rd(sys.argv[2], "CURVE "), rd(sys.argv[2], "HEADLBL ")
assert (c14[1]["steps"] - c14[0]["steps"]) / 20 == SPU and (c13[1]["steps"] - c13[0]["steps"]) / 20 == SPU
top = max(c["steps"] for c in c14)
for lo in range(0, int(top // 1e7) + 1):
    lo_, hi_ = lo * 1e7, (lo + 1) * 1e7
    a = [c for c in c13 if lo_ < c["steps"] <= hi_]; b = [c for c in c14 if lo_ < c["steps"] <= hi_]
    hh = [h for h in h14 if lo_ < (h["it"] + 1) * SPU <= hi_]
    if not b:
        continue
    rl = [c["relabel"] for c in a if c.get("relabel")]
    hear, lab, wm = (sum(h[k] for h in hh) for k in ("hear", "labelled", "world_meal"))
    print(json.dumps(dict(window=f"{lo}e7-{lo + 1}e7",
        s13=dict(frontier_end=a[-1]["frontier"] if a else None, labels_per_100k_steps=round(sum(c["n_labels"] for c in a) / max(len(a), 1) * 1e5 / SPU),
                 curve_samples=len(a), relabel_labelled_over_hear=[sum(r["n_labelled"] for r in rl), sum(r["n_hear"] for r in rl)]),
        s14=dict(frontier_end=b[-1]["frontier"], partial_window=bool(b[-1]["steps"] < hi_ - SPU * 20), labels_per_100k_steps=round(lab / max(len(hh), 1) * 1e5 / SPU),
                 curve_sample_check=round(sum(c["n_labels"] for c in b) / max(len(b), 1) * 1e5 / SPU), updates=len(hh),
                 head_label_share=round(lab / max(hear, 1), 4), world_meal_share_of_labels=round(wm / max(lab, 1), 4)))))
