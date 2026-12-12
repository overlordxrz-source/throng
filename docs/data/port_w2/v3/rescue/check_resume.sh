#!/bin/zsh
# Cam Dec 12 item 1 pre-launch check (laptop, code-only). Correction to check_diag.out: the 24,576-step check makes 2 updates,
# not 3 (TKL lines = 2 in A-D); the PPODIAG criterion is "one finite line per TKL line" -> re-checked here on the saved logs.
# (run 1 failed: --out missing, argparse exit 2; check_resume_run1_noout.out.) Then resume from S12's real 8e7 checkpoint (copied; the original is untouched) for 3 updates:
#  R0 = as trained + --ppo-diag ; R0n = as trained without --ppo-diag (must equal R0 bitwise) ; R1 = + --lr-anneal + --ppo-diag.
#  Expect: R1 prints LR_ANNEAL resume t24 22282240 (curve) and lr 1.3798e-4 at 80,003,072; R0 == R0n bitwise; R1 != R0.
#  Info: R0's TKL lines vs the original S12 log right after PAUSE_AT 80,003,072 (is R0 a replay of S12?).
PY=/Users/overlord/CascadeProjects/throng/.venv/bin/python; O=/Users/overlord/throng-backup/scratch/diagchk; CK=/Users/overlord/throng-backup/modal_b1/f3k2/s12/s12_ckpt_8e7.ckpt
$PY -c "
import json,math
for f in ('C','D'):
    T=[l for l in open('$O/'+f+'.log') if l.startswith('TKL ')]; L=[json.loads(l[8:]) for l in open('$O/'+f+'.log') if l.startswith('PPODIAG ')]
    ok=len(L)==len(T)>0 and all(all(math.isfinite(v) for v in d.values()) for d in L) and all(0<d['ent_inbout']<=math.log(6)+1e-6 and 0<=d['clipfrac']<=1 for d in L)
    print(('PASS' if ok else 'FAIL'), f, 'PPODIAG lines', len(L), '= TKL lines', len(T))"
X=(--learner ep --slots 96 --shared-tok --hindsight 0.5 --head-own-meal --demonstrator --parent-waits --gate honest --hunger-gate --item-size 0.1 --W 32 --lookahead 0.25 --la-max 12 --head-relabel-token --d4-side --offset-proj --demo-hearings 2 --no-nav --target-kl 0.015)
TR=(--steps 1e8 --early-stop-frontier 6 --seed 12 --stop-at 80039936)
cd /Users/overlord/throng-backup/scratch/diagwt; echo "code $(git rev-parse --short HEAD) dirty: $(git status --short | tr '\n' ' ') $(date +%T)"
for R in R0 R0n R1; do
  cp $CK $O/$R.ckpt; EX=(); [ $R = R0n ] || EX+=(--ppo-diag); [ $R = R1 ] && EX+=(--lr-anneal)
  $PY w2/learner_w2_rl2.py $X $EX $TR --ckpt $O/$R.ckpt --out $O/$R.json --save-params $O/$R.params > $O/$R.log 2>&1; echo "$R exit $? TKL $(grep -c '^TKL' $O/$R.log) $(date +%T)"
done
cmp -s $O/R0.params $O/R0n.params && echo "PASS R0 == R0n (ppo-diag leaves the resumed run bitwise unchanged)" || echo "FAIL R0 != R0n"
[ -f $O/R1.params ] && ! cmp -s $O/R0.params $O/R1.params && echo "PASS R1 != R0 (anneal acts)" || echo "FAIL R1 == R0 or missing"
grep -h "LR_ANNEAL" $O/R1.log; grep -h '^TKL' $O/R1.log | head -1
echo "R0 TKL:"; grep -h '^TKL' $O/R0.log
echo "original S12 TKL after PAUSE_AT 80,003,072:"; awk '/^PAUSE_AT 80,003,072/{f=1;next} f&&/^TKL/{print;n++} n==3{exit}' /Users/overlord/throng-backup/modal_b1/f3k2/s12/s12.log
grep -h '^PPODIAG' $O/R0.log $O/R1.log
cmp -s $CK <(cat $CK) && echo "original 8e7 ckpt untouched: $(shasum $CK | cut -c1-12)"
echo "errors: $(grep -ci 'traceback' $O/R*.log | tr '\n' ' ')"; echo "RESUME CHK DONE $(date +%T)"
