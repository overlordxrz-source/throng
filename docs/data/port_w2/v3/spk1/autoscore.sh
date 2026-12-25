#!/bin/zsh
# waits for L1 to end, then runs the registered scoring ONCE. Never scores an unfinished L1; never overwrites an earlier score.
P=~/throng-backup/scratch/spk; cd $P; PY=/Users/overlord/CascadeProjects/throng/.venv/bin/python
[ -e score.out ] && { echo "score.out exists: not scoring again"; exit 1; }
while ! grep -qE "L1 DONE|L1 FAILED|QUEUE STOP|FUTILITY" queue.out; do pgrep -f "drive.sh L1" > /dev/null || { sleep 5; grep -qE "L1 DONE|L1 FAILED|QUEUE STOP|FUTILITY" queue.out || { echo "AUTOSCORE: L1 driver gone without an end line"; exit 1; }; }; sleep 20; done
u=$($PY -c "import numpy as np;print(int(np.load('L1.npz',allow_pickle=True)['u']))"); echo "L1 ended at u $u $(date +%T)"
[ "$u" = 600 ] || [ "$u" = 400 ] || { echo "AUTOSCORE: L1 not final, nothing scored"; exit 1; }
./score.sh; echo "AUTOSCORE ENDED $(date +%T)"
