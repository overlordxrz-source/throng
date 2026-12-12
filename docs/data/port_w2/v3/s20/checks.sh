#!/bin/zsh
# Stage 2.0 all-stripped code checks (Cam Dec 12 ~07:15Z item 4a), laptop. Code: s20-allstrip (diagwt), vs 3979abf (copy in $O/ref).
#  1 unit tests (w2/test_any_meal.py)
#  2 flag-off identity: rl2 training (scratch 2 updates; resumed S12 8e7 5 updates) params bitwise == 3979abf;
#    rl2 3000-step eval JSON (mode 0) on S13 1e8 params equal to 3979abf's except the new keys; rl_traj eval: shared npz fields equal
#  3 counter: flag OFF -> solved records with a stored spot != the item = 0 (the tie: 0 / 120,630 before); flag ON > 0 expected
#  4 flag ON, all-stripped recipe (no --d4-side, no relabel, + --mem-any-meal --lr-anneal --ppo-diag): trains 3 updates from
#    scratch; KV_COMPARE: rebuilt memory == stored memory (count mismatch 0, content 0) and loss / grad old == new
PY=/Users/overlord/CascadeProjects/throng/.venv/bin/python; O=/Users/overlord/throng-backup/scratch/s20chk; rm -rf $O; mkdir -p $O
CK=/Users/overlord/throng-backup/modal_b1/f3k2/s12/s12_ckpt_8e7.ckpt; P13=/Users/overlord/throng-backup/modal_b1/f3k2/s13/s13_10e7.params
W=/Users/overlord/throng-backup/scratch/diagwt; git -C $W worktree add -f $O/ref 3979abf > /dev/null 2>&1
XT=(--learner ep --slots 96 --shared-tok --hindsight 0.5 --head-own-meal --demonstrator --parent-waits --gate honest --hunger-gate --item-size 0.1 --W 32 --lookahead 0.25 --la-max 12 --head-relabel-token --d4-side --offset-proj --demo-hearings 2)
XS=(--learner ep --slots 96 --shared-tok --hindsight 0.5 --head-own-meal --demonstrator --parent-waits --gate honest --hunger-gate --item-size 0.1 --W 32 --lookahead 0.25 --la-max 12 --offset-proj --demo-hearings 2 --mem-any-meal)
TK=(--no-nav --target-kl 0.015)
echo "new $(git -C $W rev-parse --short HEAD) dirty: $(git -C $W status --short | tr '\n' ' ') | ref $(git -C $O/ref rev-parse --short HEAD) $(date +%T)"
cd $W; $PY w2/test_any_meal.py | tail -1
for R in ref new; do D=$W; [ $R = ref ] && D=$O/ref; cd $D
  $PY w2/learner_w2_rl2.py $XT $TK --steps 24576 --early-stop-frontier 6 --seed 12 --out $O/$R.tr.json --save-params $O/$R.tr.params > $O/$R.tr.log 2>&1
  cp $CK $O/$R.ck; $PY w2/learner_w2_rl2.py $XT $TK --steps 1e8 --early-stop-frontier 6 --seed 12 --stop-at 80044032 --ckpt $O/$R.ck --out $O/$R.rs.json --save-params $O/$R.rs.params > $O/$R.rs.log 2>&1
  $PY w2/learner_w2_rl2.py $XT $TK --seed 13 --init-params $P13 --d-fixed 12 --eval-necessity 0 --eval-steps 3000 --out $O/$R.ev.json > $O/$R.ev.log 2>&1
  $PY w2/learner_w2_rl_traj.py $XT --seed 13 --init-params $P13 --d-fixed 12 --eval-necessity 0 --eval-steps 3000 --traj-out $O/$R.tj.npz --out $O/$R.tj.json > $O/$R.tj.log 2>&1
  echo "$R done $(date +%T)"; done
cmp -s $O/ref.tr.params $O/new.tr.params && echo "PASS flag-off scratch params bitwise" || echo "FAIL flag-off scratch"
cmp -s $O/ref.rs.params $O/new.rs.params && echo "PASS flag-off resumed params bitwise" || echo "FAIL flag-off resumed"
$PY - $O <<'PYE'
import sys, json, numpy as np
O = sys.argv[1]; a = json.load(open(f"{O}/ref.ev.json"))["modes"]["0"]; b = json.load(open(f"{O}/new.ev.json"))["modes"]["0"]
new = set(b) - set(a); diff = [k for k in a if a[k] != b[k]]
print(("PASS" if not diff else "FAIL"), "flag-off eval: shared keys equal", len(a), "differ", diff, "| new keys", sorted(new))
print(("PASS" if b["solved_records_wrong"] == 0 and b["solved_records"] > 0 else "FAIL"), "flag-off counter: solved", b["solved_records"], "wrong", b["solved_records_wrong"])
x = np.load(f"{O}/ref.tj_m0.npz"); y = np.load(f"{O}/new.tj_m0.npz"); sh = [k for k in x.files if k in y.files]; bad = [k for k in sh if not np.array_equal(x[k], y[k])]
print(("PASS" if not bad and sh else "FAIL"), "flag-off traj: shared fields", len(sh), "unequal", bad, "| new", sorted(set(y.files) - set(x.files)))
PYE
cd $W
$PY w2/learner_w2_rl2.py $XS $TK --seed 13 --init-params $P13 --d-fixed 12 --eval-necessity 0 --eval-steps 3000 --out $O/on.ev.json > $O/on.ev.log 2>&1 && $PY -c "
import json;b=json.load(open('$O/on.ev.json'))['modes']['0'];print('INFO flag-ON eval (S13 1e8 params, trained with the tie; no D4/relabel in the net -> init may mismatch): solved',b['solved_records'],'wrong',b['solved_records_wrong'],'rate',round(b['wrong_label_rate'],4),'dem',b['solved_records_dem'],b['solved_records_wrong_dem'])" || echo "INFO flag-on eval on S13 params did not run (net shape without D4): $(tail -1 $O/on.ev.log | cut -c1-150)"
$PY w2/learner_w2_rl2.py $XS $TK --lr-anneal --ppo-diag --steps 36864 --early-stop-frontier 6 --seed 20 --out $O/on.tr.json --save-params $O/on.tr.params > $O/on.tr.log 2>&1; echo "flag-ON all-stripped training exit $? TKL $(grep -c '^TKL' $O/on.tr.log) PPODIAG $(grep -c '^PPODIAG' $O/on.tr.log)"
KV_COMPARE=1 $PY w2/learner_w2_rl2.py $XS $TK --steps 24576 --early-stop-frontier 6 --seed 20 --out $O/on.kv.json > $O/on.kv.log 2>&1; grep -h "KV_MEMCHECK\|KV_COMPARE" $O/on.kv.log
$PY w2/learner_w2_rl2.py $XS $TK --seed 20 --init-params $O/on.tr.params --d-fixed 3 --eval-necessity 0 --eval-steps 3000 --out $O/on.ev2.json > $O/on.ev2.log 2>&1 && $PY -c "
import json;b=json.load(open('$O/on.ev2.json'))['modes']['0'];print('INFO flag-ON eval (3-update all-stripped net, d3): solved',b['solved_records'],'wrong',b['solved_records_wrong'],'rate',round(b['wrong_label_rate'],4))"
$PY w2/learner_w2_rl_traj.py $XS --seed 20 --init-params $O/on.tr.params --d-fixed 3 --eval-necessity 0 --eval-steps 600 --traj-out $O/on.tj.npz --out $O/on.tj.json > $O/on.tj.log 2>&1; echo "flag-ON traj eval exit $?"
echo "errors: $(grep -ci traceback $O/*.log | grep -v ':0' | tr '\n' ' ')"
git -C $W worktree remove --force $O/ref; echo "S20 CHECKS DONE $(date +%T)"
