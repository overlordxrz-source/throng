#!/bin/zsh
# usage: drive.sh NAME SEED MODE UPDATES   Power-aware driver: 20-update chunks with exact resume. Runs on mains, or on battery above 50%;
# otherwise it waits. Stops for good at UPDATES, on two failed chunks in a row, if STOP_<NAME> exists, or by the registered futility rule at 400.
P=~/throng-backup/scratch/spk; cd $P; export SPK_PY=$P/frozen/spk1.py; N=$1; S=$2; M=$3; U=$4; F=$P/$N.npz; bad=0
PY=/Users/overlord/CascadeProjects/throng/.venv/bin/python
u() { [ -s $F ] && $PY -c "import numpy as np;print(int(np.load('$F',allow_pickle=True)['u']))" || echo 0 }
while [ $(u) -lt $U ]; do
  [ -e $P/STOP_$N ] && { echo "$N stopped by file"; exit 0; }
  pct=$(pmset -g batt | grep -oE '[0-9]+%' | tr -d '%'); if ! pmset -g batt | grep -q "AC Power" && [ ${pct:-100} -le 50 ]; then echo "waiting for mains ($pct%) $(date +%T)"; sleep 300; continue; fi
  nice -n 5 ./s.sh $F --spk learn --spk-seed $S --train-mode $M --updates $U --chunk 20 --resume $F --spk-lr 0.1 --spk-ent 0.003 >> $N.log 2>&1 && bad=0 || bad=$((bad+1))
  [ $bad -ge 2 ] && { echo "$N FAILED twice $(date +%T)"; exit 1; }
  $PY - $F $N $M <<'Q' || exit 0
import numpy as np, sys
z=np.load(sys.argv[1],allow_pickle=True); h=list(z['hist'])[-20:]; nd=sum(x['nd']*x['n'] for x in h)/sum(x['n'] for x in h); u=int(z['u'])
print(f"{sys.argv[2]} u {u} nd(last20) {nd:.3f} mi {h[-1]['mi']:.2f} words {h[-1]['words']} s/upd {(h[-1]['t']-h[0]['t'])/max(len(h)-1,1):.0f}",flush=True)
if u==400 and sys.argv[3]=="0" and nd<=.20: print(sys.argv[2],"FUTILITY STOP at 400"); sys.exit(1)
Q
done; echo "$N DONE u $(u) $(date)"
