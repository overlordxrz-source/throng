#!/bin/zsh
# Gate + baselines for SPK-1 on the frozen build (spk/frozen/spk1.py). No training of anything except the 3-update k=0 plumbing check.
P=~/throng-backup/scratch/spk; cd $P; export SPK_PY=$P/frozen/spk1.py; B=~/throng-backup/modal_b1/f3k2
until grep -q "GAP DONE" ../legalmem/gap.out; do sleep 10; done
r() { n=$1; shift; nice -n 5 ./s.sh $P/$n.json --spk eval "$@" > $n.log 2>&1; echo "$n exit $? rows $(grep -c SPKEVAL $n.log) $(date +%T)"; }
r g_s13 --table perm:0,unif,mix:.3:0,mix:.475:0,mix:.3:1,mix:.475:1
LISTENER=$B/s11/s11_10e7.params r g_s11 --table perm:0,mix:.3:0,mix:.475:0,mix:.3:1,mix:.475:1
nice -n 5 ./s.sh $P/g_k0.npz --k-kin 0 --updates 2 > g_k0.log 2>&1; echo "g_k0 exit $? $(date +%T)"
r base_a --table perm:1,perm:2,$(python3 -c "print(','.join(f'rand:{i}' for i in range(30)))")
r base_b --table $(python3 -c "print(','.join(f'rand:{i}' for i in range(30,60)))")
echo "GATE DONE errors $(cat g_*.log base_*.log | grep -cE 'Traceback|Error') $(date)"
