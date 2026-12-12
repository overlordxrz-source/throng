#!/bin/zsh
# Stage 2.0 head label checks (Cam Dec 12 ~20:10Z item 2), laptop. New code = diagwt working tree (s20-allstrip + head
# label), ref = 821b7dc (worktree in $O/ref).
#  1 unit tests: w2/test_head_any_meal.py (11 tests, 4 broken versions) + w2/test_any_meal.py
#  2 flag OFF == 821b7dc bitwise: (a) all-stripped recipe + anneal + ppo-diag, scratch 24576 steps; (b) F3-K2 recipe, scratch
#    24576 steps; (c) 3000-step eval JSON (mode 0, 3 modes for the 3-mode path) on (a)'s params: all keys equal
#  3 flag ON (registered recipe: all-stripped + --head-any-meal + anneal + ppo-diag): trains 36864 steps; HEADLBL every update;
#    item-meal labels == the called sector always (item_meal_label_ne_called == 0); params differ from flag off (negative
#    control: the label is live); eval runs with the flag; chunked resume (20 + 10) == straight 30 bitwise
#  4 INFO: S13 1e8 (own D4 net, tie removed: any-meal memory + head label), 1 update: the label mix under a trained policy
PY=/Users/overlord/CascadeProjects/throng/.venv/bin/python; O=/Users/overlord/throng-backup/scratch/s20bchk; rm -rf $O; mkdir -p $O
P13=/Users/overlord/throng-backup/modal_b1/f3k2/s13/s13_10e7.params
W=/Users/overlord/throng-backup/scratch/diagwt; git -C $W worktree add -f $O/ref 821b7dc > /dev/null 2>&1
XT=(--learner ep --slots 96 --shared-tok --hindsight 0.5 --head-own-meal --demonstrator --parent-waits --gate honest --hunger-gate --item-size 0.1 --W 32 --lookahead 0.25 --la-max 12 --head-relabel-token --d4-side --offset-proj --demo-hearings 2)
XS=(--learner ep --slots 96 --shared-tok --hindsight 0.5 --head-own-meal --demonstrator --parent-waits --gate honest --hunger-gate --item-size 0.1 --W 32 --lookahead 0.25 --la-max 12 --offset-proj --demo-hearings 2 --mem-any-meal)
TK=(--no-nav --target-kl 0.015); XE=(--lr-anneal --ppo-diag)
echo "new $(git -C $W rev-parse --short HEAD) dirty: $(git -C $W status --short | tr '\n' ' ') | ref $(git -C $O/ref rev-parse --short HEAD) $(date +%T)"
cd $W; $PY w2/test_head_any_meal.py | tail -1; $PY w2/test_any_meal.py | tail -1
for R in ref new; do D=$W; [ $R = ref ] && D=$O/ref; cd $D
  $PY w2/learner_w2_rl2.py $XS $TK $XE --steps 24576 --early-stop-frontier 6 --seed 20 --out $O/$R.s.json --save-params $O/$R.s.params > $O/$R.s.log 2>&1
  $PY w2/learner_w2_rl2.py $XT $TK --steps 24576 --early-stop-frontier 6 --seed 12 --out $O/$R.f.json --save-params $O/$R.f.params > $O/$R.f.log 2>&1
  $PY w2/learner_w2_rl2.py $XS $TK $XE --seed 20 --init-params $O/ref.s.params --d-fixed 12 --eval-necessity 0,3,4 --eval-steps 3000 --out $O/$R.ev.json > $O/$R.ev.log 2>&1
  echo "$R done $(date +%T)"; done
cmp -s $O/ref.s.params $O/new.s.params && echo "PASS flag-off all-stripped scratch params bitwise" || echo "FAIL flag-off all-stripped scratch"
cmp -s $O/ref.f.params $O/new.f.params && echo "PASS flag-off F3-K2 scratch params bitwise" || echo "FAIL flag-off F3-K2 scratch"
cmp -s $O/ref.ev.json $O/new.ev.json && echo "PASS flag-off eval JSON identical (modes 0,3,4)" || echo "FAIL flag-off eval JSON"
cd $W
$PY w2/learner_w2_rl2.py $XS --head-any-meal $TK $XE --steps 36864 --early-stop-frontier 6 --seed 20 --out $O/on.json --save-params $O/on.params > $O/on.log 2>&1
echo "flag-ON training exit $? TKL $(grep -c '^TKL' $O/on.log) PPODIAG $(grep -c '^PPODIAG' $O/on.log) HEADLBL $(grep -c '^HEADLBL' $O/on.log)"; grep '^HEADLBL' $O/on.log
$PY - $O/on.log <<'PYE'
import sys, json
L = [json.loads(l.split(" ", 1)[1]) for l in open(sys.argv[1]) if l.startswith("HEADLBL")]
ok = L and all(d["item_meal_label_ne_called"] == 0 for d in L) and sum(d["item_meal"] for d in L) > 0 and all(d["labelled"] == d["item_meal"] + d["world_meal"] for d in L)
print(("PASS" if ok else "FAIL"), "flag-ON: item-meal labels == called sector in every update; labelled = item + world;", "world-meal labels", sum(d["world_meal"] for d in L), "of", sum(d["labelled"] for d in L), "; of those != called sector", sum(d["world_meal_label_ne_called"] for d in L))
PYE
$PY w2/learner_w2_rl2.py $XS $TK $XE --steps 36864 --early-stop-frontier 6 --seed 20 --save-params $O/off3.params --out $O/off3.json > $O/off3.log 2>&1
cmp -s $O/on.params $O/off3.params && echo "FAIL negative control: flag ON params == flag OFF (label not live)" || echo "PASS negative control: flag ON params differ from flag OFF (36864 steps)"
$PY w2/learner_w2_rl2.py $XS --head-any-meal $TK $XE --seed 20 --init-params $O/on.params --d-fixed 12 --eval-necessity 0,3,4 --eval-steps 3000 --out $O/on.ev.json > $O/on.ev.log 2>&1; echo "flag-ON eval exit $?"
$PY w2/learner_w2_rl2.py $XS --head-any-meal $TK $XE --steps 245760 --early-stop-frontier 6 --seed 21 --save-params $O/st.params --out $O/st.json > $O/st.log 2>&1
$PY w2/learner_w2_rl2.py $XS --head-any-meal $TK $XE --steps 245760 --early-stop-frontier 6 --seed 21 --ckpt $O/ch.ck --stop-at 163840 --out $O/ch1.json > $O/ch1.log 2>&1
$PY w2/learner_w2_rl2.py $XS --head-any-meal $TK $XE --steps 245760 --early-stop-frontier 6 --seed 21 --ckpt $O/ch.ck --save-params $O/ch.params --out $O/ch.json > $O/ch2.log 2>&1
cmp -s $O/st.params $O/ch.params && echo "PASS flag-ON chunked resume (20 + 10) == straight 30 bitwise" || echo "FAIL flag-ON chunked resume"
$PY w2/learner_w2_rl2.py ${XS/--offset-proj/--offset-proj --d4-side} --head-any-meal $TK $XE --init-params $P13 --steps 12288 --early-stop-frontier 6 --seed 13 --out $O/s13.json > $O/s13.log 2>&1; echo "INFO S13 1e8 own net, any-meal + head label, 1 update (exit $?):"; grep '^HEADLBL' $O/s13.log
echo "errors: $(grep -ci traceback $O/*.log | grep -v ':0' | tr '\n' ' ')"
git -C $W worktree remove --force $O/ref; echo "S20B CHECKS DONE $(date +%T)"
