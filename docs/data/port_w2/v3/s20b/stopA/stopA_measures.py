"""Cam Dec 13 ~11:40Z stop-A measures, from existing eval trajectory files (no new runs).

Usage: python stopA_measures.py TRAJ_NPZ [TRAJ_NPZ ...]   (prints one JSON line per file)

Per hearing (a step with hear=1) the bout runs from that hearing to the next close (item / T_max / death),
as in w2/traj_analysis.bouts. For each hearing:
  - own-meal label (stage-1 rule, relabel ignored): the bout closes by eating the item (cl_item at its close step);
  NOT computed here: any-meal labels and the memory wrong-label rate. The trajectory files' `ate` is
  `on_item & ~dead` (learner_w2_rl_traj.py), so world-food meals are not recorded (checked: 0 ate steps off the
  item in S13 and S14 at 1e7 d=3). A first version derived them from `ate` and read 0 everywhere; removed.
  The wrong-label rate comes from the eval JSON closure counts instead (wrong_from_closures.py).
'Later' = not the token's first hearing in this life (first=0); memory-only (Nov 16) = later and not demonstrated.
Word-blind test (c): the head call hl at hearings; the trajectory files do not store the word, so the test is
whether hl varies at all (top-call share, entropy) and whether it carries information about the referent's sector
(mutual information hl;sec, in bits), with a shuffled-sector control (should be ~0).
"""
import json
import sys

import numpy as np


def mi_bits(x, y, k=8):
    j = np.zeros((k, k))
    np.add.at(j, (x, y), 1)
    j /= max(j.sum(), 1)
    px, py = j.sum(1, keepdims=True), j.sum(0, keepdims=True)
    nz = j > 0
    return float((j[nz] * np.log2(j[nz] / (px @ py)[nz])).sum())


def ent_bits(x, k=8):
    p = np.bincount(x, minlength=k) / max(len(x), 1)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def run(f):
    z = dict(np.load(f))
    Wn, T, N = z["hear"].shape
    close = z["cl_item"] | z["cl_tmax"] | z["cl_death"]
    rows = []
    for w in range(Wn):
        for n in range(N):
            hs = np.flatnonzero(z["hear"][w, :, n]); cl = np.flatnonzero(close[w, :, n]);
            for s0 in hs:
                e = cl[cl >= s0]
                if len(e) == 0:
                    continue
                s1 = e[0]
                rows.append((bool(z["first"][w, s0, n]), bool(z["dem"][w, s0, n]), int(z["d"][w, s0, n]), int(z["sec"][w, s0, n]),
                             int(z["hl"][w, s0, n]), bool(z["cl_item"][w, s1, n])))
    R = np.array(rows, dtype=np.int64).reshape(-1, 6)
    first, dem, d, sec, hl, own = R.T
    later = first == 0
    memonly = later & (dem == 0)
    # check: every item close is also an ate step (else 'ate' does not include the item meal)
    ci = z["cl_item"]; ate_at_item_close = float(z["ate"][ci].mean()) if ci.any() else None
    rng = np.random.default_rng(0)
    out = dict(file=f.split("/")[-1], hearings=int(len(R)), world_steps=int(Wn * T), check_ate_at_item_close=ate_at_item_close)

    def blk(mask):
        n_ = int(mask.sum())
        if n_ == 0:
            return dict(n=0)
        h, s = hl[mask], sec[mask]
        top = np.bincount(h, minlength=8)
        return dict(n=n_, own_meal_share=round(float(own[mask].mean()), 4), head_acc=round(float((h == s).mean()), 4), head_top=int(top.argmax()), head_top_share=round(float(top.max() / n_), 4),
                    head_entropy_bits=round(ent_bits(h), 3), mi_head_sec_bits=round(mi_bits(h, s), 4),
                    mi_shuffled_bits=round(mi_bits(h, rng.permutation(s)), 4), sec_entropy_bits=round(ent_bits(s), 3))
    out["all"] = blk(np.ones(len(R), bool))
    out["first"] = blk(first == 1)
    out["later"] = blk(later)
    out["memory_only"] = blk(memonly)
    out["demonstrated"] = blk(dem == 1)
    # Nov 16 yield: memory-only own-meal / any-meal labels per 100k hearings
    out["yield_per_100k_hearings"] = dict(memory_only_own_meal=round(1e5 * float((memonly & (own == 1)).sum()) / max(len(R), 1), 1),
                                          memory_only=round(1e5 * float(memonly.sum()) / max(len(R), 1), 1))
    return out


if __name__ == "__main__":
    for f in sys.argv[1:]:
        print(json.dumps(run(f)), flush=True)
