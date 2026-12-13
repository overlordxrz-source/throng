"""Memory wrong-label rate from an eval JSON's closure counts (Cam Dec 13 stop-A item b).

closures[<type>_all] = [bouts closed this way, of them with a world-food meal before the close] (learner eval).
Under --mem-any-meal a bout's memory record closes at its first meal, so a bout with a world meal before its close
writes a WRONG record, and an item-closed bout without one writes a RIGHT record. Proxy:
  wrong = item_w + tmax_w + death_w ;  right = item_n - item_w ;  rate = wrong / (wrong + right).
It assumes one solved record per bout; checked against the exact counters (solved_records_wrong / solved_records)
in the files that have both (the smoke's d12_24k evals and the 3e7 stop-A eval).
Usage: python wrong_from_closures.py EVAL_JSON [...]
"""
import json
import sys

for f in sys.argv[1:]:
    s = open(f).read()
    d, _ = json.JSONDecoder().raw_decode(s)          # copies made with `modal volume get ... -` carry a trailer line
    m = d["modes"]["0"]; c = m["closures"]
    w = c["item_all"][1] + c["tmax_all"][1] + c["death_all"][1]; r = c["item_all"][0] - c["item_all"][1]
    out = dict(file=f.split("/")[-1], proxy_wrong=w, proxy_right=r, proxy_rate=round(w / max(w + r, 1), 4))
    if "solved_records" in m:
        out.update(exact_solved=m["solved_records"], exact_wrong=m["solved_records_wrong"], exact_rate=round(m["solved_records_wrong"] / max(m["solved_records"], 1), 4))
    print(json.dumps(out))
