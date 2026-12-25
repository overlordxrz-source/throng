#!/bin/zsh
# top-word versions of the 20 tables; one listener per process (2 processes)
S=~/throng-backup/scratch/spk; B=~/throng-backup/modal_b1/spk1b; T=~/throng-backup/scratch/spk1b; export SPK_PY=$T/spk1b.py
one() { local l=$1 L=$2; local t=(); for k in L N; do for s in 4 5 6 7 8; do t+=(top:$B/$L$k$s/$L$k$s.npz); done; done
  for ks in 10 11; do LISTENER=~/throng-backup/modal_b1/f3k2/$l/${l}_10e7.params nice -n 5 $S/s.sh $T/top_${l}_$ks.json --spk eval --modes 0 --spk-seed $ks --table ${(j:,:)t} > $T/top_${l}_$ks.log 2>&1; echo "$l $ks exit $?"; done }
one s13 S13 & one s11 S11 & wait; echo TOP ENDED
