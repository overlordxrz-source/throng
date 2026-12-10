#!/bin/zsh
# Client-kill test 2 (route 2: deploy + spawn). kill -9 the spawning client 20 s after the container's start line; watch the
# volume until DONE / exit; then stop the deployed app.
export MODAL_PROFILE=bazingagi1 PYTHONUNBUFFERED=1; M=/Users/overlord/.venv/bin/modal; PY=/Users/overlord/.venv/bin/python; D=~/throng-smoke/b1/killtest; TAG=dec10b
cd /Users/overlord/CascadeProjects/throng
TW_APP=throng-twkill2 SEED_CAP=0.07 TW_SHA=52d53b6a66e273eefd7acff73b12bb2a2b603d25 nohup $PY scripts/modal_spawn_twin.py --killtest $TAG --wait > $D/launch2.log 2>&1 &
CP=$!; echo "$(date +%T) launched client pid $CP" > $D/kt2.out
(nohup ~/throng-smoke/item_watch_b1.sh throng-twkill2 1.053 0.07 > /dev/null 2>&1 &)
cd /tmp
for i in $(seq 1 120); do $M volume get throng-runs-b1 twin/killtest_$TAG/run.out - 2>/dev/null | grep -q "container start" && break; sleep 5; done
echo "$(date +%T) container start seen: $($M volume get throng-runs-b1 twin/killtest_$TAG/run.out - 2>/dev/null | grep 'container start')" >> $D/kt2.out
sleep 20; kill -9 $CP; sleep 1; kill -0 $CP 2>/dev/null && echo "$(date +%T) CLIENT STILL ALIVE?!" >> $D/kt2.out || echo "$(date +%T) client pid $CP killed (-9)" >> $D/kt2.out
pgrep -fl "modal_spawn_twin" >> $D/kt2.out || echo "$(date +%T) no local spawn process remains" >> $D/kt2.out
for i in $(seq 1 40); do
  R=$($M volume get throng-runs-b1 twin/killtest_$TAG/run.out - 2>/dev/null); L=$($M volume get throng-runs-b1 twin/killtest_$TAG/ledger.json - 2>/dev/null | grep -o '"used_s": [0-9.]*')
  echo "$(date +%T) $L | $(echo $R | grep -E 'TWIN [0-9]e7 done|TWIN eval|TWIN_K2_DONE|container exit|FAILED|CRASH' | tr '\n' ' ')" >> $D/kt2.out
  echo $R | grep -q "container exit" && break; sleep 20
done
$M app list --json 2>/dev/null | python3 -c "import json,sys;[print(a) for a in json.load(sys.stdin) if a['description']=='throng-twkill2']" >> $D/kt2.out
$M volume ls throng-runs-b1 twin/killtest_$TAG >> $D/kt2.out 2>&1
$M app stop -y throng-twkill2 >> $D/kt2.out 2>&1; echo "$(date +%T) KT2 DRIVER DONE (deployed app stopped)" >> $D/kt2.out
