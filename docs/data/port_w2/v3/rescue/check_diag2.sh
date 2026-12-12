#!/bin/zsh
# Bitwise re-check after --ppo-diag moved to every 8th sequence: from S12's 8e7 checkpoint, 5 updates, R0 (diag) == R0n
# (no diag; params from time_arms t/R0n5) bitwise; and the f3k2 from-scratch 2-update run with the flag == A (52d53b6).
PY=/Users/overlord/CascadeProjects/throng/.venv/bin/python; O=/Users/overlord/throng-backup/scratch/diagchk; CK=/Users/overlord/throng-backup/modal_b1/f3k2/s12/s12_ckpt_8e7.ckpt
X=(--learner ep --slots 96 --shared-tok --hindsight 0.5 --head-own-meal --demonstrator --parent-waits --gate honest --hunger-gate --item-size 0.1 --W 32 --lookahead 0.25 --la-max 12 --head-relabel-token --d4-side --offset-proj --demo-hearings 2 --no-nav --target-kl 0.015)
cd /Users/overlord/throng-backup/scratch/diagwt; echo "code $(git rev-parse --short HEAD) dirty: $(git status --short | tr '\n' ' ')"
cp $CK $O/c2R0.ckpt; $PY w2/learner_w2_rl2.py $X --ppo-diag --steps 1e8 --early-stop-frontier 6 --seed 12 --stop-at 80044032 --ckpt $O/c2R0.ckpt --out $O/c2R0.json --save-params $O/c2R0.params > $O/c2R0.log 2>&1
cmp -s $O/c2R0.params $O/t/R0n5.params && echo "PASS resumed diag(1/8) == no diag, 5 updates" || echo "FAIL resumed"
$PY w2/learner_w2_rl2.py $X --ppo-diag --steps 24576 --early-stop-frontier 6 --seed 12 --out $O/c2C.json --save-params $O/c2C.params > $O/c2C.log 2>&1
cmp -s $O/c2C.params $O/A.params && echo "PASS scratch diag(1/8) == 52d53b6, 2 updates" || echo "FAIL scratch"
echo "PPODIAG lines $(grep -c '^PPODIAG' $O/c2R0.log) / TKL $(grep -c '^TKL' $O/c2R0.log); $(grep '^PPODIAG' $O/c2R0.log | head -1)"
echo "errors: $(grep -ci traceback $O/c2*.log | tr '\n' ' ')"; echo CHK2 DONE
