#!/bin/zsh
# Cam Dec 12 ~00:45Z item 1b (container side of scripts/modal_rescue.py): resume S12's 8e7 checkpoint ($M/r.ckpt, copied by
# run_arm) with the f3k2 training flags exactly as seeds 11-13 (run_seed_modal.sh X), plus --ppo-diag, plus ARM_EXTRA
# (R1: --lr-anneal). Two legs, 3000 s chunks, idempotent (a retried container resumes from the volume). After BOTH legs the
# v3 eval at 1e8, then at 9e7, mode 0 only (true calls; eval worlds are seeded seed*1000+w, independent of the mode list, so this equals the
# mode-0 part of the seeds' 0,3,4 eval): d12, 24k steps, the seeds' eval flags. R0 then re-evaluates S12's ORIGINAL 9e7
# params the same way (positive control: must reproduce the seeds' Modal value .8386).
SP=/mnt/runs; PY=python3; cd /root/tt
ARM=${ARM:?}; M=$SP/rescue/$ARM; mkdir -p $M
trap '[ $? -eq 0 ] && touch $M/RESULTS_DONE' EXIT          # Cam Dec 12 ~07:15Z item 3: the item's results exist (a clean exit); a Modal retry then skips
XT="--learner ep --slots 96 --shared-tok --hindsight 0.5 --head-own-meal --demonstrator --parent-waits --gate honest --hunger-gate --item-size 0.1 --W 32 --lookahead 0.25 --la-max 12 --head-relabel-token --d4-side --offset-proj --demo-hearings 2"
X="$XT --no-nav --target-kl 0.015 --ppo-diag ${ARM_EXTRA:-}"
TR="--steps 1e8 --early-stop-frontier 6 --seed 12 --ckpt $M/r.ckpt --max-seconds 3000 --out $M/r_train.json"
echo "RESCUE $ARM start $(date '+%H:%M:%S') X: $X"
for K in 9 10; do
  ST=""; [ $K -lt 10 ] && ST="--stop-at ${K}e7"
  if [ -f $M/r_${K}e7.params ]; then echo "RESCUE $ARM ${K}e7 training already done (container retry)"
  else for i in $(seq 1 200); do $PY w2/learner_w2_rl2.py ${=X} ${=TR} ${=ST} --save-params $M/r_${K}e7.params >> $M/r.log 2>&1
    [ -f $M/r_${K}e7.params ] && break; [ -f $M/r_train.json ] && break; grep -q Traceback $M/r.log && { echo "RESCUE $ARM CRASH"; exit 1; }; done; fi
  [ -f $M/r_ckpt_${K}e7.ckpt ] || cp $M/r.ckpt $M/r_ckpt_${K}e7.ckpt
  echo "RESCUE $ARM ${K}e7 $(grep -o 'frontier [0-9.]*' $M/r.log | tail -1) $(grep '^PPODIAG' $M/r.log | tail -200 | python3 -c "
import sys,json,numpy as np;r=[json.loads(l[8:]) for l in sys.stdin];print('last200 ent_inbout %.4f kl_med %.4f clipfrac %.3f' % tuple(np.mean([x[k] for x in r]) for k in ('ent_inbout','kl_median','clipfrac'))) if r else print('no PPODIAG')") $(grep '^TKL' $M/r.log | tail -1 | cut -c1-160) $(date '+%H:%M:%S')"
  [ -f $M/r_train.json ] && break
done
echo "RESCUE $ARM TRAINING DONE $(date '+%H:%M:%S')"
for K in 10 9; do                                                   # the primary reading (1e8) first: a cap hit cuts the least important item
  EL=$M/r_${K}e7_d12_24k.json; [ -f $EL ] || $PY w2/learner_w2_rl2.py ${=XT} --no-nav --target-kl 0.015 --seed 12 --init-params $M/r_${K}e7.params --d-fixed 12 --eval-necessity 0 --eval-steps 24000 --out $EL >> $M/r_evals.log 2>&1
  echo "RESCUE $ARM ${K}e7 EVAL $(python3 -c "
import json,numpy as np;m=json.load(open('$EL'))['modes']['0'];r=np.array(m['hungry_reach_2nd_half_nd_bysec']);n=np.array(m['hungry_bouts_2nd_half_nd_bysec'])
o=lambda ix:round(float((r[ix]*n[ix]).sum()/n[ix].sum()),4);print(dict(nd=round(m['hungry_reach_2nd_half_nd'],4),card=o([0,2,4,6]),diag=o([1,3,5,7]),n=int(n.sum()),bysec=[round(x,3) for x in r]))" 2>&1 | tail -1) $(date '+%H:%M:%S')"
done
echo "RESCUE $ARM EVALS DONE $(date '+%H:%M:%S')"
if [ $ARM = R0 ] && [ ! -f $M/ctl_s12_9e7_d12_24k.json ]; then
  $PY w2/learner_w2_rl2.py ${=XT} --no-nav --target-kl 0.015 --seed 12 --init-params $SP/seeds/s12/s12_9e7.params --d-fixed 12 --eval-necessity 0 --eval-steps 24000 --out $M/ctl_s12_9e7_d12_24k.json >> $M/r_evals.log 2>&1
  echo "RESCUE CONTROL S12 original 9e7 nd $(python3 -c "import json;print(round(json.load(open('$M/ctl_s12_9e7_d12_24k.json'))['modes']['0']['hungry_reach_2nd_half_nd'],4))") (seeds' Modal value .8386) $(date '+%H:%M:%S')"
fi
