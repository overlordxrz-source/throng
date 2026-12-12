#!/bin/zsh
# checks2.out FAIL: the resume fix used shape (N,); the checkpoint's world state is batched (W, N). Fixed. Re-check only the
# resumed identity: S12 8e7, 5 updates, flag off, params bitwise == 3979abf (ref.rs.params).
PY=/Users/overlord/CascadeProjects/throng/.venv/bin/python; O=/Users/overlord/throng-backup/scratch/s20chk; W=/Users/overlord/throng-backup/scratch/diagwt; CK=/Users/overlord/throng-backup/modal_b1/f3k2/s12/s12_ckpt_8e7.ckpt
XT=(--learner ep --slots 96 --shared-tok --hindsight 0.5 --head-own-meal --demonstrator --parent-waits --gate honest --hunger-gate --item-size 0.1 --W 32 --lookahead 0.25 --la-max 12 --head-relabel-token --d4-side --offset-proj --demo-hearings 2)
cd $W; echo "code $(git rev-parse --short HEAD) dirty: $(git status --short | tr '\n' ' ') $(date +%T)"
cp $CK $O/new3.ck; $PY w2/learner_w2_rl2.py $XT --no-nav --target-kl 0.015 --steps 1e8 --early-stop-frontier 6 --seed 12 --stop-at 80044032 --ckpt $O/new3.ck --out $O/new3.rs.json --save-params $O/new3.rs.params > $O/new3.rs.log 2>&1
cmp -s $O/ref.rs.params $O/new3.rs.params && echo "PASS flag-off resumed params bitwise (5 updates)" || echo "FAIL flag-off resumed"
echo "errors: $(grep -ci traceback $O/new3.rs.log)"; echo "CHECKS3 DONE $(date +%T)"
