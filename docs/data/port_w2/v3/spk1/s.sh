#!/bin/zsh
# usage: s.sh OUT.json|npz  <spk1 args...>   (S13 1e8 listener, frozen; legal any-meal memory; d 12)
P=~/throng-backup/scratch/spk; O=$1; shift; cd ~/throng-backup/scratch/diagwt; export PYTHONPATH=$PWD:$PWD/scripts DEMO_BOUTS=${DEMO_BOUTS:-16}
exec /Users/overlord/CascadeProjects/throng/.venv/bin/python ${SPK_PY:-$P/spk1.py} --learner ep --slots 96 --shared-tok --hindsight 0.5 --head-own-meal --demonstrator --parent-waits --gate honest --hunger-gate --item-size 0.1 --W 32 --lookahead 0.25 --la-max 12 --head-relabel-token --d4-side --offset-proj --demo-hearings 2 --no-nav --target-kl 0.015 --mem-any-meal --seed 13 --init-params ${LISTENER:-$HOME/throng-backup/modal_b1/f3k2/s13/s13_10e7.params} --d-fixed 12 --eval-steps 3000 --out $O "$@"
