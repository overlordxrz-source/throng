#!/bin/zsh
# RE-TIMING after --ppo-diag moved to 1/8 of the batch (diag uncommitted at run time; see the code line). Pre-launch timing (advisor: R1 at annealed LR never hits the KL cut -> more minibatch work per update; the PPODIAG pass
# on top). Laptop, from S12's real 8e7 checkpoint (copies). Per-update time = (t25 - t5) / 20 cancels compile.
# Arms: R0n (no diag), R0 (diag), R1 (diag + anneal). The 5-update times come from check_resume.out (23 / 23 / 29 s).
PY=/Users/overlord/CascadeProjects/throng/.venv/bin/python; O=/Users/overlord/throng-backup/scratch/diagchk/t2; mkdir -p $O; CK=/Users/overlord/throng-backup/modal_b1/f3k2/s12/s12_ckpt_8e7.ckpt
X=(--learner ep --slots 96 --shared-tok --hindsight 0.5 --head-own-meal --demonstrator --parent-waits --gate honest --hunger-gate --item-size 0.1 --W 32 --lookahead 0.25 --la-max 12 --head-relabel-token --d4-side --offset-proj --demo-hearings 2 --no-nav --target-kl 0.015)
cd /Users/overlord/throng-backup/scratch/diagwt; echo "code $(git rev-parse --short HEAD) dirty: $(git status --short | tr '\n' ' ') load $(uptime | sed 's/.*averages: //')"
for N in 5 25; do for R in R0n R0 R1; do
  cp $CK $O/$R$N.ckpt; EX=(); [ $R = R0n ] || EX+=(--ppo-diag); [ $R = R1 ] && EX+=(--lr-anneal)
  t0=$(date +%s.%N 2>/dev/null || python3 -c 'import time;print(time.time())'); t0=$(python3 -c 'import time;print(time.time())')
  $PY w2/learner_w2_rl2.py $X $EX --steps 1e8 --early-stop-frontier 6 --seed 12 --stop-at $((80003072 + N * 8192)) --ckpt $O/$R$N.ckpt --out $O/$R$N.json --save-params $O/$R$N.params > $O/$R$N.log 2>&1
  t1=$(python3 -c 'import time;print(time.time())'); echo "$R N=$N exit $? TKL $(grep -c '^TKL' $O/$R$N.log) wall $(python3 -c "print(round($t1-$t0,1))") s mb_done $(grep '^TKL' $O/$R$N.log | python3 -c "import sys,json;r=[json.loads(l[4:]) for l in sys.stdin];print(sum(x['mb_done'] for x in r),'/',sum(x['mb_total'] for x in r))") load $(uptime | sed 's/.*averages: //')"
done; done
echo "TIME DONE $(date +%T)"
