#!/bin/zsh
# Free local evals, NO training: stage-1 brains (S11, S13; own nets: D4) with ONLY the memory close changed to the legal
# any-meal form (--mem-any-meal). v3 population (d12, 24k). Same command as docs/data/port_w2/v3/s20/checks2.sh.
PY=/Users/overlord/CascadeProjects/throng/.venv/bin/python; O=~/throng-backup/scratch/legalmem; B=~/throng-backup/modal_b1/f3k2
XT=(--learner ep --slots 96 --shared-tok --hindsight 0.5 --head-own-meal --demonstrator --parent-waits --gate honest --hunger-gate --item-size 0.1 --W 32 --lookahead 0.25 --la-max 12 --head-relabel-token --d4-side --offset-proj --demo-hearings 2 --no-nav --target-kl 0.015 --mem-any-meal)
cd ~/throng-backup/scratch/diagwt; echo "code $(git rev-parse --short HEAD) dirty:[$(git status --short | tr '\n' ' ')] $(date)"
ev() { s=$1; k=$2; m=$3; es=$4; t=s${s}_${k}e7_m${m//,/}_$es; [ -s $O/$t.json ] || nice -n 5 $PY w2/learner_w2_rl2.py $XT --seed $s --init-params $B/s$s/s${s}_${k}e7.params --d-fixed 12 --eval-necessity $m --eval-steps $es --out $O/$t.json > $O/$t.log 2>&1; echo "$t exit $? $(date +%T)"; }
ev 13 10 0,3,4 3000
ev 11 10 0,3,4 3000
for k in 10 9 8; do ev 11 $k 0 24000; done
for k in 9 8; do ev 13 $k 0 24000; done
echo "tracebacks: $(grep -l Traceback $O/*.log | wc -l)"; echo "LEGALMEM DONE $(date)"
