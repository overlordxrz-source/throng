#!/bin/zsh
# scorebuild = the frozen build plus ONE reporting field (early deaths per world, for the life bootstrap); score.py checks that unif and perm:0
# reproduce the frozen build's reference numbers exactly.
# SPK-1 scoring, run once after L1, D1, L2, L3 are final. Same keys, build and settings as the reference tables (spk-seed 0, VW 32, 3000 steps).
P=~/throng-backup/scratch/spk; cd $P; export SPK_PY=$P/scorebuild/spk1.py
T=(); for n in L1 D1 L2 L3; do [ -s $n.npz ] && T+=($P/$n.npz); done
nice -n 5 ./s.sh $P/score_main.json --spk eval --modes 0,3 --table unif,perm:0,${(j:,:)T} > score_main.log 2>&1; echo "score_main exit $?"
nice -n 5 ./s.sh $P/score_top.json --spk eval --modes 0 --table top:${(j|,top:|)T} > score_top.log 2>&1; echo "score_top exit $?"
/Users/overlord/CascadeProjects/throng/.venv/bin/python score.py | tee score.out
