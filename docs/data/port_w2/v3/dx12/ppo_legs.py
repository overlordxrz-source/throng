"""Cam Dec 11 check b: per-leg PPO statistics from the seeds' rl2 logs (TKL lines; legs split at PAUSE_AT / TRAINED):
target-KL cut fraction (1 - minibatches done / total), share of iterations cut, median KL at the cut, median dparam.
Entropy, median KL over all minibatches and clipfrac are NOT logged by rl2. Usage: ppo_legs.py s11.log [s12.log ...]"""
import sys, json, numpy as np
for f in sys.argv[1:]:
    legs = [[]]
    for l in open(f):
        if l.startswith("PAUSE_AT") or l.startswith("TRAINED"): legs.append([])
        elif l.startswith("TKL "): legs[-1].append(json.loads(l[4:]))
    legs = [g for g in legs if g]; print(f.split("/")[-1], "legs", len(legs))
    for i, g in enumerate(legs):
        ks = [x["kl_stop"] for x in g if x["kl_stop"] is not None]
        print("  %2de7 n_it %4d cut %.3f its_cut %.3f kl_at_cut_med %s dparam_med %.1f" % (i + 1, len(g), 1 - sum(x["mb_done"] for x in g) / sum(x["mb_total"] for x in g),
              len(ks) / len(g), ("%.4f" % np.median(ks)) if ks else "-", np.median([x["dparam"] for x in g])))
