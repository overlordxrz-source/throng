#!/bin/zsh
# SPK-1 queue, one run at a time: L1, then the deaf-trained arm D1, then L2, L3. Stops if L1 ends by the futility rule or any run fails.
P=~/throng-backup/scratch/spk; cd $P; U() { /Users/overlord/CascadeProjects/throng/.venv/bin/python -c "import numpy as np;print(int(np.load('$P/$1.npz',allow_pickle=True)['u']))" }
for j in "L1 1 0" "D1 1 4" "L2 2 0" "L3 3 0"; do set -- ${=j}; ./drive.sh $1 $2 $3 600 || { echo "QUEUE STOP: $1 failed"; exit 1; }
  [ "$1" = L1 ] && [ "$(U L1)" -lt 600 ] && { echo "QUEUE STOP: L1 ended at $(U L1)"; exit 0; }; done; echo "QUEUE DONE $(date)"
