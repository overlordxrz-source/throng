#!/bin/zsh
# One-seed launch with Cam's Dec 10 rule 2: deploy + spawn (the spawner must EXIT), item watch, the cap line within ~2 min,
# the first leg boundary (1e7) crossed on its own -> LAUNCHED. Then waits for the verdict / exit and stops the deployed app.
# usage: seed_launch.sh SEED RUNID
S=$1; RID=$2; export MODAL_PROFILE=bazingagi1 PYTHONUNBUFFERED=1; M=/Users/overlord/.venv/bin/modal; PY=/Users/overlord/.venv/bin/python
O=~/throng-smoke/b1/launch/s${S}_launch.out; log() { echo "$(date '+%b %d %H:%M:%S') $*" >> $O; }
vget() { (cd /tmp && $M volume get throng-runs-b1 $1 - 2>/dev/null) }
cd /Users/overlord/CascadeProjects/throng
SEED_VARIANT=f3k2 SEED_APP=throng-f3k2s$S SEED_CAP=6.0 $PY scripts/modal_spawn_seed.py --seed $S --run-id $RID > ~/throng-smoke/b1/launch/s${S}_spawn.log 2>&1; rc=$?
log "S$S spawner exit code $rc: $(grep -E 'deploying|SPAWNED|REFUSED|Error' ~/throng-smoke/b1/launch/s${S}_spawn.log | tr '\n' ' ')"
[ $rc = 0 ] || { log "S$S SPAWN FAILED"; exit 1; }
pgrep -f "modal_spawn_seed.py --seed $S" > /dev/null && log "S$S SPAWNER STILL ALIVE?!" || log "S$S spawner process has exited"
(nohup ~/throng-smoke/item_watch_b1.sh throng-f3k2s$S 1.053 6.0 > /dev/null 2>&1 &)
t0=$(date +%s); c=""
while [ -z "$c" ] && [ $(( $(date +%s) - t0 )) -lt 150 ]; do c=$(vget seeds/s$S/run.out | grep "container start" | tail -1); [ -z "$c" ] && sleep 10; done
[ -n "$c" ] && log "S$S CAP LINE ($(( $(date +%s) - t0 )) s after the spawn): $c" || { log "S$S NO CAP LINE within ~2.5 min: CHECK"; osascript -e "display notification \"S$S no cap line\" with title \"THRONG\""; }
while true; do r=$(vget seeds/s$S/run.out)
  echo "$r" | grep -qE "J1L S$S CRASH|LEDGER: cap|LEDGER cap time" && { log "S$S PROBLEM: $(echo "$r" | tail -3 | tr '\n' ' ')"; break; }
  l=$(echo "$r" | grep -E "^J1L S$S 1e7 (frontier|[0-9])"); [ -n "$l" ] && { log "S$S LAUNCHED: crossed 1e7 on its own: $l"; osascript -e "display notification \"S$S launched (past 1e7)\" with title \"THRONG\"" 2>/dev/null; break; }
  sleep 120; done
while true; do r=$(vget seeds/s$S/run.out); echo "$r" | grep -q "container exit" && echo "$r" | grep -qE "V3 S$S (VERDICT|NO VERDICT)|CRASH|LEDGER" && break
  l=$(echo "$r" | grep -E "^J1L S$S [0-9]+e7 (frontier|[0-9])" | tail -1); [ "$l" != "$last" ] && { log "S$S $l"; last=$l; }; sleep 300; done
log "S$S END: $(echo "$r" | grep -E "V3 S$S|container exit|CRASH|LEDGER" | tr '\n' ' ')"
$M app stop -y throng-f3k2s$S >> $O 2>&1; log "S$S deployed app stop requested; DRIVER DONE"
osascript -e "display notification \"S$S finished\" with title \"THRONG\"" 2>/dev/null
