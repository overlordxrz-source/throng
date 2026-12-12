#!/bin/zsh
# Rerun of checks.sh's INFO line 4 (it failed: a zsh substitution passed "--offset-proj --d4-side" as one argument).
# S13 1e8 params in their own net (D4 side stream on), tie removed: --mem-any-meal + --head-any-meal, relabel off; 2 updates.
PY=/Users/overlord/CascadeProjects/throng/.venv/bin/python; O=/Users/overlord/throng-backup/scratch/s20bchk
P13=/Users/overlord/throng-backup/modal_b1/f3k2/s13/s13_10e7.params; cd /Users/overlord/throng-backup/scratch/diagwt
$PY w2/learner_w2_rl2.py --learner ep --slots 96 --shared-tok --hindsight 0.5 --head-own-meal --demonstrator --parent-waits --gate honest --hunger-gate --item-size 0.1 --W 32 --lookahead 0.25 --la-max 12 --offset-proj --d4-side --demo-hearings 2 --mem-any-meal --head-any-meal --no-nav --target-kl 0.015 --lr-anneal --ppo-diag --init-params $P13 --steps 16384 --early-stop-frontier 6 --seed 13 --out $O/s13b.json > $O/s13b.log 2>&1
echo "exit $? ; tracebacks $(grep -c Traceback $O/s13b.log)"; grep '^HEADLBL' $O/s13b.log
grep -q '^HEADLBL' $O/s13b.log && $PY - $O/s13b.log <<'PYE'
import sys, json
L = [json.loads(l.split(" ", 1)[1]) for l in open(sys.argv[1]) if l.startswith("HEADLBL")]
t = {k: sum(d[k] for d in L) for k in L[0] if k != "it"}
print("INFO S13 trained policy: labelled", t["labelled"], "of", t["hear"], "hearings; world-meal share of labels", round(t["world_meal"] / max(t["labelled"], 1), 3),
      "; item-meal label != called", t["item_meal_label_ne_called"], "; world-meal labels != called sector", round(t["world_meal_label_ne_called"] / max(t["world_meal"], 1), 3))
PYE
