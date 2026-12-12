# Re-check of checks.sh's "FAIL flag-off eval JSON": that line compared the whole files with cmp, which can never pass
# (cfg stores each run's own --out path, and the new flag's default). Correct criterion: every result key equal per mode.
import json
O = "/Users/overlord/throng-backup/scratch/s20bchk"
a = json.load(open(f"{O}/ref.ev.json")); b = json.load(open(f"{O}/new.ev.json")); ca, cb = a["cfg"], b["cfg"]
print("cfg keys differing:", {k: (ca.get(k), cb.get(k)) for k in set(ca) | set(cb) if ca.get(k) != cb.get(k)})
ok = a["modes"].keys() == b["modes"].keys() and all(a["modes"][m] == b["modes"][m] for m in a["modes"])
print(("PASS" if ok else "FAIL"), "flag-off eval: all result keys equal in modes", sorted(a["modes"]), "(", sum(len(v) for v in a["modes"].values()), "keys )")
