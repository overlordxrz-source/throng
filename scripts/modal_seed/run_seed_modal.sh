#!/bin/zsh
# MODAL container version of docs/data/port_w2/j1/run_seed.sh (the seed-9 recipe; only the seed / paths / chunk length
# changed: --max-seconds 3000 instead of 480; chunked resume is deterministic, so the dynamics are unchanged), plus the
# 3-table verdict (verdict3) at the end. Legs are idempotent, so a preempted / retried container resumes from the volume.
# Cam Nov 18 ~16:06Z / ~16:15Z J1 learner (M's card: yes, stage 1): seed 9 = relabel + --no-nav + 4-WAY + target-KL .015 +
# --d4-side (the ep learner's D4-tied side path, w2/d4.py EpAgentDevD4), to 1e8; launched after the J1 reference + twin and
# the merged-learner checks (j1/learner_checks). Same structure as e1/run_e1l.sh: per 1e7 params + checkpoint + per-sector
# tables at d = 3 / 12 / 21 + Cam's head watch (head_later.py + cut); early stop A (head later d = 3 < .25 at 3e7);
# WATCH_REPORT if < .50 at 3e7; early stop B (frontier <= 6 at 5e7); final d = 12 evals lengthened; bar3 vs the J1
# reference (j1_ref_mean.json) and the J1 twin (tw_eval_d12.json). Reports at 3e7 / 5e7 / 1e8.
SP=/mnt/runs; R=/root/aux; TRJ=/root/aux; BAR=/root/aux; PY=python3
cd /root/tt
S=${1:?seed}; M=$SP/seeds/${OUTTAG:-s$S}; mkdir -p $M
trap '[ $? -eq 0 ] && touch $M/RESULTS_DONE' EXIT          # Cam Dec 12 ~07:15Z item 3: the item's results exist (a clean exit); a Modal retry then skips
# smoke-only overrides (defaults = the registered recipe: legs of 1e7, 10 legs, 3000 s chunks, no extra flags)
LEGSTEP=${LEGSTEP:-1e7}; NLEG=${NLEG:-10}; CHUNK=${CHUNK:-3000}; SMOKE=${SMOKE:-0}; EXTRA_TR=${EXTRA_TR:-}
TOTAL=$(python3 -c "print('1e8' if '$LEGSTEP' == '1e7' and $NLEG == 10 else int(float('$LEGSTEP') * $NLEG))")
XT="--learner ep --slots 96 --shared-tok --hindsight 0.5 --head-own-meal --demonstrator --parent-waits --gate honest --hunger-gate --item-size 0.1 --W 32 --lookahead 0.25 --la-max 12 --head-relabel-token --d4-side ${XT_EXTRA:-}"
[ -n "${XT_FULL:-}" ] && XT="$XT_FULL"                    # stage 2.0 (Cam Dec 12): the all-stripped learner flags replace the stage-1 set
X="$XT --no-nav --target-kl 0.015 ${X_EXTRA:-}"            # X_EXTRA (stage 2): --lr-anneal --ppo-diag (training + rl2 evals; not the traj evals)
TR="--steps $TOTAL --early-stop-frontier 6 --seed $S --ckpt $M/s$S.ckpt --max-seconds $CHUNK --out $M/s${S}_train.json $EXTRA_TR"
echo "J1L S$S start $(date '+%H:%M:%S')"
for K in $(seq 1 $NLEG); do
  [ -f $M/s${S}_${K}e7.params ] && [ -f $M/s${S}_${K}e7_bysec.txt ] && { echo "J1L S$S ${K}e7 leg already done (idempotent; container retry)"; continue; }
  ST=""; [ $K -lt $NLEG ] && ST="--stop-at $(python3 -c "print('${K}e7' if '$LEGSTEP' == '1e7' else int(float('$LEGSTEP') * $K))")"
  N0=$(grep -c '^TKL' $M/s$S.log 2>/dev/null); N0=${N0:-0}
  for i in $(seq 1 200); do $PY w2/learner_w2_rl2.py ${=X} ${=TR} ${=ST} --save-params $M/s${S}_${K}e7.params >> $M/s$S.log 2>&1
    [ -f $M/s${S}_${K}e7.params ] && break; [ -f $M/s${S}_train.json ] && break; grep -q Traceback $M/s$S.log && { echo "J1L S$S CRASH"; exit 1; }; done
  cp $M/s$S.ckpt $M/s${S}_ckpt_${K}e7.ckpt
  for d in 3 12 21; do $PY w2/learner_w2_rl_traj.py ${=XT} --seed $S --init-params $M/s${S}_${K}e7.params --d-fixed $d --eval-necessity 0 --traj-out $M/s${S}_${K}e7_traj_d$d.npz --out $M/s${S}_${K}e7_traj_d$d.json >> $M/s${S}_evals.log 2>&1; done
  python3 $TRJ/bysec.py $M/s${S}_${K}e7_traj_d3_m0.npz $M/s${S}_${K}e7_traj_d12_m0.npz $M/s${S}_${K}e7_traj_d21_m0.npz > $M/s${S}_${K}e7_bysec.txt 2>&1
  FR=$(grep -o "frontier [0-9.]*" $M/s$S.log | tail -1); echo "J1L S$S ${K}e7 $FR $(date '+%H:%M:%S')"; grep "later_right" $M/s${S}_${K}e7_bysec.txt
  echo "J1L S$S ${K}e7 WATCH head_later $(python3 /root/aux/head_later.py $M/s${S}_${K}e7_traj_d3_m0.npz $M/s${S}_${K}e7_traj_d12_m0.npz $M/s${S}_${K}e7_traj_d21_m0.npz 2>&1) cut $(grep '^TKL' $M/s$S.log | tail -n +$((N0+1)) | python3 -c "
import sys,json;r=[json.loads(l[4:]) for l in sys.stdin];print('this-leg %.3f (n_it %d; chunk restarts replay <= 20 its)' % (1-sum(x['mb_done'] for x in r)/max(sum(x['mb_total'] for x in r),1), len(r)))")"
  if [ $K -eq 3 ]; then
    $PY w2/learner_w2_rl2.py ${=X} --seed $S --init-params $M/s${S}_3e7.params --d-fixed 3 --eval-necessity 0,3,4 --out $M/s${S}_3e7_d3.json >> $M/s${S}_evals.log 2>&1
    HA=$(python3 -c "import json;print(json.load(open('$M/s${S}_3e7_d3.json'))['modes']['0']['head_acc_later'])"); echo "J1L S$S 3e7 head later d=3 $HA"
    python3 -c "import sys; sys.exit(0 if float('$HA') >= 0.50 else 1)" || echo "J1L S$S 3e7 WATCH_REPORT head later d=3 $HA < .50 (Cam 18:35Z: report at once; recipe unchanged)"
    python3 -c "import sys; sys.exit(0 if float('$HA') >= 0.25 else 1)" || { echo "J1L S$S EARLY_STOP_A head $HA (FAIL)"; exit 0; }
  fi
  grep -q "EARLY_STOP frontier" $M/s$S.log && { echo "J1L S$S EARLY_STOP_B (FAIL) $(date '+%H:%M:%S')"; exit 0; }
  [ -f $M/s${S}_train.json ] && break
done
if [ "$SMOKE" = 1 ] && [ "${VERDICT:-}" != v3 ]; then      # smoke (old rule): the verdict step on a SYNTHETIC table; a v3 smoke runs the real v3 block below on tiny evals (bar JSONs + a bysec file), and decomp on the real leg-2 npz
  python3 - "$M" <<'PYS'
import json, sys
M = sys.argv[1]; base = dict(hungry_2nd_true=0.95, hungry_2nd_shuffled=0.40, hungry_2nd_wiped=0.30, life_ratio=5.0, life_lb=4.5, need=0.8959, head_later=0.95, bouts_2nd_half={"0": 2500})
for k in (8, 9, 10): json.dump(base, open(f"{M}/v3_syn_{k}e7_bar.json", "w"))
open(f"{M}/syn_bysec.txt", "w").write("== x\n  later_right  reach by sector 0.95 0.94 0.92 0.97 0.95 0.96 0.96 0.95  n [1]\n  later_right  reach by sector 0.9 0.9 0.9 0.9 0.9 0.9 0.9 0.9  n [1]\n")
PYS
  python3 /root/aux/verdict3.py $M/v3_syn_{8,9,10}e7_bar.json $M/syn_bysec.txt > $M/v3_syn_verdict.json
  python3 /root/aux/decomp_d12.py $M/s${S}_${NLEG}e7_traj_d12_m0.npz > $M/smoke_decomp.json
  echo "SMOKE V3 synthetic verdict PASS=$(python3 -c "import json;print(json.load(open('$M/v3_syn_verdict.json'))['PASS'])") decomp_n=$(python3 -c "import json;d=json.load(open('$M/smoke_decomp.json'));print(list(d.values())[0]['later_all']['n'])") $(date '+%H:%M:%S')"
  exit 0
fi
if [ "${VERDICT:-}" = v3 ]; then   # ---- MEASUREMENT RULE v3 (Cam Nov 24 ~23:55Z): reach on non-demonstrated bouts, fixed 24k horizon ----
  V3_KS=${V3_KS:-"8 9 10"}; V3_ES=${V3_ES:-24000}                     # smoke-only overrides; defaults = the registered v3 reading
  for K in ${=V3_KS}; do
    P=$M/s${S}_${K}e7.params; [ -f $P ] || { echo "V3 S$S no params for ${K}e7 (early stop?)"; continue; }
    E=$M/v3_s${S}_${K}e7_d12.json; EL=$M/v3_s${S}_${K}e7_d12_24k.json
    [ -f $E ] || $PY w2/learner_w2_rl2.py ${=X} --seed $S --init-params $P --d-fixed 12 --eval-necessity 0 --out $E >> $M/v3_s${S}.log 2>&1
    [ -f $EL ] || $PY w2/learner_w2_rl2.py ${=X} --seed $S --init-params $P --d-fixed 12 --eval-necessity 0,3,4 --eval-steps $V3_ES --out $EL >> $M/v3_s${S}.log 2>&1
    BAR_ES=$V3_ES python3 $BAR/bar3v3.py $E $EL $REF_FILE $TWIN_FILE > $M/v3_s${S}_${K}e7_bar.json
    echo "V3 S$S ${K}e7 LABELS $(python3 -c "import json;m=json.load(open('$EL'))['modes']['0'];g=lambda k: m.get(k) or 0;c=m.get('closures',{});cd=[c.get(n+'_dem',[0,0]) for n in ('item','tmax','death')];sw,sr,sd,srd=g('solved_records'),g('solved_records_wrong'),g('solved_records_dem'),g('solved_records_wrong_dem');print(dict(solved=sw,wrong=sr,rate_all=sr/max(sw,1),rate_dem=srd/max(sd,1),rate_nd=(sr-srd)/max(sw-sd,1),dem_item_bouts_world_first=cd[0][1]/max(cd[0][0],1),dem_bouts_world_meal_any_close=sum(x[1] for x in cd)/max(sum(x[0] for x in cd),1),closures_dem=dict(zip(('item','tmax','death'),cd))))")"
    echo "V3 S$S ${K}e7 BAR $(python3 -c "import json;b=json.load(open('$M/v3_s${S}_${K}e7_bar.json'));print({k: b[k] for k in ('true_nd','shuffled_nd','wiped_nd','need','life_ratio','life_lb','head_later','bouts_nd','PASS')})") $(date '+%H:%M:%S')"
  done
  VB=(); for K in ${=V3_KS}; do VB+=($M/v3_s${S}_${K}e7_bar.json); done
  if [ -f $VB[1] ] && [ -f $VB[2] ] && [ -f $VB[3] ]; then
    python3 $BAR/verdict3v3.py $VB > $M/v3_s${S}_verdict.json
    echo "V3 S$S VERDICT $(python3 -c "import json;v=json.load(open('$M/v3_s${S}_verdict.json'));print({k: v[k] for k in ('mean_true','mean_shuffled','mean_wiped','need','c_reach','c_shuf30','c_2x','mean_life_ratio','life_lbs','c_life','final_dead','PASS')})") $(date '+%H:%M:%S')"
  else
    echo "V3 S$S NO VERDICT: fewer than 3 tables (early stop = FAIL as registered) $(date '+%H:%M:%S')"
  fi
  exit 0
fi
P=$M/s${S}_10e7.params; [ -f $P ] || P=$(ls -t $M/s${S}_*e7.params | head -1)
$PY w2/learner_w2_rl2.py ${=X} --seed $S --init-params $P --d-fixed 12 --eval-necessity 0,3,4 --out $M/s${S}_eval_d12.json >> $M/s${S}_evals.log 2>&1
cp $M/s${S}_eval_d12.json $M/s${S}_eval_d12_long.json
for ES in 6000 12000 24000; do
  NB=$(python3 -c "import json;m=json.load(open('$M/s${S}_eval_d12_long.json'))['modes'];print(int(min(m['0']['hungry_bouts_2nd_half'], m['3']['hungry_bouts_2nd_half'])))"); [ $NB -ge 2000 ] && break
  $PY w2/learner_w2_rl2.py ${=X} --seed $S --init-params $P --d-fixed 12 --eval-necessity 0,3,4 --eval-steps $ES --out $M/s${S}_eval_d12_long.json >> $M/s${S}_evals.log 2>&1
done
python3 $BAR/bar3.py $M/s${S}_eval_d12.json $M/s${S}_eval_d12_long.json ${REF_FILE:-$R/j1_ref_mean.json} ${TWIN_FILE:-$R/tw_eval_d12.json} > $M/s${S}_bar.json
grep -q '"PASS": true' $M/s${S}_bar.json && echo "J1L S$S PASS $(date '+%H:%M:%S')" || echo "J1L S$S FAIL $(date '+%H:%M:%S')"

# ---- 3-table verdict (= docs/data/port_w2/j1/verdict3.sh, container paths) ----
for K in 8 9 10; do
  P=$M/s${S}_${K}e7.params; E=$M/v3_s${S}_${K}e7_d12.json; EL=$M/v3_s${S}_${K}e7_d12_long.json
  if [ $K -eq 10 ] && [ -f $M/s${S}_eval_d12_long.json ]; then cp $M/s${S}_eval_d12.json $E; cp $M/s${S}_eval_d12_long.json $EL
  else
    $PY w2/learner_w2_rl2.py ${=X} --seed $S --init-params $P --d-fixed 12 --eval-necessity 0,3,4 --out $E >> $M/v3_s${S}.log 2>&1; cp $E $EL
    for ES in 6000 12000 24000; do
      NB=$(python3 -c "import json;m=json.load(open('$EL'))['modes'];print(int(min(m['0']['hungry_bouts_2nd_half'], m['3']['hungry_bouts_2nd_half'])))"); [ $NB -ge 2000 ] && break
      $PY w2/learner_w2_rl2.py ${=X} --seed $S --init-params $P --d-fixed 12 --eval-necessity 0,3,4 --eval-steps $ES --out $EL >> $M/v3_s${S}.log 2>&1
    done
  fi
  python3 $BAR/bar3.py $E $EL ${REF_FILE:-$R/j1_ref_mean.json} ${TWIN_FILE:-$R/tw_eval_d12.json} > $M/v3_s${S}_${K}e7_bar.json
  python3 /root/aux/decomp_d12.py $M/s${S}_${K}e7_traj_d12_m0.npz > $M/v3_s${S}_${K}e7_decomp.json
done
python3 /root/aux/verdict3.py $M/v3_s${S}_{8,9,10}e7_bar.json $M/s${S}_10e7_bysec.txt > $M/v3_s${S}_verdict.json
echo "V3 S$S VERDICT $(python3 -c "import json;v=json.load(open('$M/v3_s${S}_verdict.json'));print({k: v[k] for k in ('mean_true','mean_shuffled','mean_wiped','need','c_reach','c_shuf30','c_2x','mean_life_ratio','life_lbs','c_life','final_dead','PASS')})") $(date '+%H:%M:%S')"
