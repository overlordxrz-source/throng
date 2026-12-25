#!/bin/zsh
# Queued after run.sh: the missing v3 pieces for S13 with legal memory (shuffled + life at 8e7, 9e7; 3000 steps) and the
# count-based demonstration ceiling (first 16 bouts of a life, whatever the word) at 24k. Free, no training.
R=/Users/overlord/CascadeProjects/throng/.venv/bin/python; O=~/throng-backup/scratch/legalmem; B=~/throng-backup/modal_b1/f3k2/s13; C=~/throng-backup/scratch/cnt
until grep -q "LEGALMEM DONE" $O/run.out; do sleep 15; done
XT=(--learner ep --slots 96 --shared-tok --hindsight 0.5 --head-own-meal --demonstrator --parent-waits --gate honest --hunger-gate --item-size 0.1 --W 32 --lookahead 0.25 --la-max 12 --head-relabel-token --d4-side --offset-proj --demo-hearings 2 --no-nav --target-kl 0.015 --mem-any-meal --seed 13 --d-fixed 12)
cd ~/throng-backup/scratch/diagwt; export PYTHONPATH=$PWD:$PWD/scripts
for k in 9 8; do nice -n 5 $R w2/learner_w2_rl2.py $XT --init-params $B/s13_${k}e7.params --eval-necessity 0,3,4 --eval-steps 3000 --out $O/s13_${k}e7_m034_3000.json > $O/s13_${k}e7_m034_3000.log 2>&1; echo "s13_${k}e7_m034_3000 exit $? $(date +%T)"; done
DEMO_BOUTS=16 nice -n 5 $R $C/learner_cnt.py $XT --init-params $B/s13_10e7.params --eval-necessity 0 --eval-steps 24000 --out $C/s13_b16_24000.json > $C/s13_b16_24000.log 2>&1; echo "s13_b16_24000 exit $? $(date +%T)"
echo "GAP DONE $(date)"
