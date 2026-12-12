#!/bin/zsh
# checks.out FAIL "flag-off resumed": an old checkpoint has no "recw" in the world state (KeyError in step). Fixed (add it as
# zeros on resume). Re-check: resumed S12 8e7, 5 updates, flag off: params bitwise == 3979abf (ref.rs.params from checks.sh).
# checks.out's first INFO line is INVALID (S13's D4-trained params loaded into a net built without --d4-side). Valid INFO:
# S13 1e8 params with S13's OWN net flags (tie + relabel), only the memory close changed (--mem-any-meal): the wrong-label
# rate a trained stage-1 policy would write under any-meal labels (d12, 3000 and 24000 steps, mode 0); flag off alongside.
PY=/Users/overlord/CascadeProjects/throng/.venv/bin/python; O=/Users/overlord/throng-backup/scratch/s20chk; W=/Users/overlord/throng-backup/scratch/diagwt
CK=/Users/overlord/throng-backup/modal_b1/f3k2/s12/s12_ckpt_8e7.ckpt; P13=/Users/overlord/throng-backup/modal_b1/f3k2/s13/s13_10e7.params
XT=(--learner ep --slots 96 --shared-tok --hindsight 0.5 --head-own-meal --demonstrator --parent-waits --gate honest --hunger-gate --item-size 0.1 --W 32 --lookahead 0.25 --la-max 12 --head-relabel-token --d4-side --offset-proj --demo-hearings 2)
TK=(--no-nav --target-kl 0.015); cd $W; echo "code $(git rev-parse --short HEAD) dirty: $(git status --short | tr '\n' ' ') $(date +%T)"
cp $CK $O/new2.ck; $PY w2/learner_w2_rl2.py $XT $TK --steps 1e8 --early-stop-frontier 6 --seed 12 --stop-at 80044032 --ckpt $O/new2.ck --out $O/new2.rs.json --save-params $O/new2.rs.params > $O/new2.rs.log 2>&1
cmp -s $O/ref.rs.params $O/new2.rs.params && echo "PASS flag-off resumed params bitwise (5 updates)" || echo "FAIL flag-off resumed"
for ES in 3000 24000; do
  $PY w2/learner_w2_rl2.py $XT $TK --mem-any-meal --seed 13 --init-params $P13 --d-fixed 12 --eval-necessity 0 --eval-steps $ES --out $O/s13am_$ES.json > $O/s13am_$ES.log 2>&1
  $PY -c "
import json;m=json.load(open('$O/s13am_$ES.json'))['modes']['0'];print('INFO S13 1e8 (own net) + any-meal, $ES steps: solved',m['solved_records'],'wrong',m['solved_records_wrong'],'rate %.4f'%m['wrong_label_rate'],'| dem solved',m['solved_records_dem'],'wrong',m['solved_records_wrong_dem'],'| nd reach %.4f'%m['hungry_reach_2nd_half_nd'])"
done
echo "S13 tie (flag off) nd reach 24k on Modal: .9854"; echo "errors: $(grep -ci traceback $O/new2.rs.log $O/s13am_*.log | tr '\n' ' ')"; echo "CHECKS2 DONE $(date +%T)"
