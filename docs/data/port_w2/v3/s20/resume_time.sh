#!/bin/zsh
# s20 all-stripped recipe (flag on, + anneal + ppo-diag), laptop, seed 20, from scratch:
#  (a) chunked resume is exact: 30 updates straight == 20 (stop-at, checkpoint) + resume to 30, params bitwise.
#  (b) cost per update vs F3-K2 (D4 tie + relabel), same seed, same 30 updates (early training only; late-run costs differ).
PY=/Users/overlord/CascadeProjects/throng/.venv/bin/python; O=/Users/overlord/throng-backup/scratch/s20chk/rt; mkdir -p $O; W=/Users/overlord/throng-backup/scratch/diagwt
XS=(--learner ep --slots 96 --shared-tok --hindsight 0.5 --head-own-meal --demonstrator --parent-waits --gate honest --hunger-gate --item-size 0.1 --W 32 --lookahead 0.25 --la-max 12 --offset-proj --demo-hearings 2 --mem-any-meal --no-nav --target-kl 0.015 --lr-anneal --ppo-diag)
XK=(--learner ep --slots 96 --shared-tok --hindsight 0.5 --head-own-meal --demonstrator --parent-waits --gate honest --hunger-gate --item-size 0.1 --W 32 --lookahead 0.25 --la-max 12 --head-relabel-token --d4-side --offset-proj --demo-hearings 2 --no-nav --target-kl 0.015)
cd $W; echo "code $(git rev-parse --short HEAD) dirty: $(git status --short | tr '\n' ' ') $(date +%T)"
t() { python3 -c 'import time;print(time.time())'; }
for N in 5 30; do for R in s20 k2; do X=($XS); [ $R = k2 ] && X=($XK)
  t0=$(t); $PY w2/learner_w2_rl2.py $X --steps $((N * 8192)) --early-stop-frontier 6 --seed 20 --out $O/$R$N.json --save-params $O/$R$N.params > $O/$R$N.log 2>&1; t1=$(t)
  echo "$R N=$N TKL $(grep -c '^TKL' $O/$R$N.log) wall $(python3 -c "print(round($t1-$t0,1))") s"; done; done
rm -f $O/c.ck; $PY w2/learner_w2_rl2.py $XS --steps $((30 * 8192)) --early-stop-frontier 6 --seed 20 --stop-at $((20 * 8192)) --ckpt $O/c.ck --out $O/c20.json --save-params $O/c20.params > $O/c.log 2>&1
$PY w2/learner_w2_rl2.py $XS --steps $((30 * 8192)) --early-stop-frontier 6 --seed 20 --ckpt $O/c.ck --out $O/c30.json --save-params $O/c30.params >> $O/c.log 2>&1
cmp -s $O/c30.params $O/s2030.params && echo "PASS s20 chunked resume (20 + 10) == straight 30, bitwise" || echo "FAIL s20 resume ($(grep -c '^TKL' $O/c.log) TKL lines)"
echo "errors: $(grep -ci traceback $O/*.log | grep -v ':0' | tr '\n' ' ')"; echo "RT DONE $(date +%T)"
