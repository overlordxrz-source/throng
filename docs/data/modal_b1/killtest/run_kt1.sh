#!/bin/zsh
# Client-kill test driver (Cam Dec 10 item 3b): launch exactly like the real runs, kill -9 the local modal client 60 s after
# the container's start line appears on the volume, then watch the volume until DONE / exit / the server timeout passes.
export MODAL_PROFILE=bazingagi1 PYTHONUNBUFFERED=1; M=/Users/overlord/.venv/bin/modal; D=~/throng-smoke/b1/killtest; TAG=dec10a
cd /Users/overlord/CascadeProjects/throng
TW_APP=throng-twkill SEED_CAP=0.10 TW_SHA=52d53b6a66e273eefd7acff73b12bb2a2b603d25 nohup $M run --detach scripts/modal_twin.py::killtest --tag $TAG > $D/launch.log 2>&1 &
CP=$!; echo "$(date +%T) launched client pid $CP" > $D/kt.out
(nohup ~/throng-smoke/item_watch_b1.sh throng-twkill 1.053 0.10 > /dev/null 2>&1 &)
cd /tmp
for i in $(seq 1 120); do $M volume get throng-runs-b1 twin/killtest_$TAG/run.out - 2>/dev/null | grep -q "container start" && break; sleep 5; done
echo "$(date +%T) container start seen: $($M volume get throng-runs-b1 twin/killtest_$TAG/run.out - 2>/dev/null | grep 'container start')" >> $D/kt.out
sleep 60; kill -9 $CP; sleep 1; kill -0 $CP 2>/dev/null && echo "$(date +%T) CLIENT STILL ALIVE?!" >> $D/kt.out || echo "$(date +%T) client pid $CP killed (-9)" >> $D/kt.out
pgrep -fl "modal run.*killtest" >> $D/kt.out || echo "$(date +%T) no local modal killtest process remains" >> $D/kt.out
for i in $(seq 1 60); do
  R=$($M volume get throng-runs-b1 twin/killtest_$TAG/run.out - 2>/dev/null); L=$($M volume get throng-runs-b1 twin/killtest_$TAG/ledger.json - 2>/dev/null | grep -o '"used_s": [0-9.]*')
  echo "$(date +%T) $L | $(echo $R | grep -E 'TWIN [0-9]e7 done|TWIN eval|TWIN_K2_DONE|container exit|FAILED|CRASH' | tr '\n' ' ')" >> $D/kt.out
  echo $R | grep -q "TWIN_K2_DONE\|container exit" && break; sleep 20
done
$M volume ls throng-runs-b1 twin/killtest_$TAG >> $D/kt.out 2>&1; echo "$(date +%T) KT DRIVER DONE" >> $D/kt.out
