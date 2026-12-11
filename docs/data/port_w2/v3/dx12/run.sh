#!/bin/zsh
# S12 decline diagnosis (registered): mem-audit traj, K = 2 world, d12, 24k, mode 0. Diag worktree d1wt (76c11ca, not edited).
cd /Users/overlord/throng-backup/scratch/d1wt; PY=/Users/overlord/CascadeProjects/throng/.venv/bin/python; O=/Users/overlord/throng-backup/scratch/dx12; F=/Users/overlord/throng-backup/modal_b1/f3k2
XT=(--learner ep --slots 96 --shared-tok --hindsight 0.5 --head-own-meal --demonstrator --parent-waits --gate honest --hunger-gate --item-size 0.1 --W 32 --lookahead 0.25 --la-max 12 --head-relabel-token --d4-side --offset-proj --demo-hearings 2)
echo "start $(date +%T) $(git rev-parse --short HEAD) dirty: $(git status --short | tr '\n' ' ')"
for J in "12 8" "12 10" "11 10"; do set -- ${=J}; S=$1; K=$2
  t=$(date +%s); $PY w2/learner_w2_rl_traj.py $XT --seed $S --init-params $F/s$S/s${S}_${K}e7.params --d-fixed 12 --eval-necessity 0 --eval-steps 24000 --mem-audit --traj-out $O/s${S}_${K}e7.npz --out $O/s${S}_${K}e7.json > $O/s${S}_${K}e7.log 2>&1; echo "s$S ${K}e7 exit $? $(( $(date +%s)-t ))s"
done
echo "DX DONE $(date +%T)"
