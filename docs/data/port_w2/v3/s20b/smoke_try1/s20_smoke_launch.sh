#!/bin/zsh
# S20-SMOKE-B launch (Cam Dec 12 ~22:05Z GO): deploy + spawn smoke_chain (the spawner must EXIT), item watch, the cap line
# within ~2.5 min; then hands over to s20_smoke_finish.sh (restartable; it sits in the cron active_run slot).
export MODAL_PROFILE=bazingagi1 PYTHONUNBUFFERED=1; M=/Users/overlord/.venv/bin/modal; PY=/Users/overlord/.venv/bin/python
O=~/throng-smoke/b1/launch/s20_smoke.out; log() { echo "$(date '+%b %d %H:%M:%S') $*" >> $O; }
vget() { (cd /tmp && $M volume get throng-runs-b1 $1 - 2>/dev/null) }
cd /Users/overlord/CascadeProjects/throng
SEED_VARIANT=s20 S20_SHA=fadf095232e35d5803c7496c1d05bbbb2d9e65de SEED_APP=throng-s20smoke SEED_CAP=0.4 $PY scripts/modal_spawn_seed.py --seed 14 --run-id S20-SMOKE-B --smoke > ~/throng-smoke/b1/launch/s20_smoke_spawn.log 2>&1; rc=$?
log "SMOKE spawner exit code $rc: $(grep -E 'deploying|SPAWNED|REFUSED|Error|remote' ~/throng-smoke/b1/launch/s20_smoke_spawn.log | tr '\n' ' ' | cut -c1-400)"
[ $rc = 0 ] || { log "SMOKE SPAWN FAILED"; exit 1; }
pgrep -f "modal_spawn_seed.py --seed 14" > /dev/null && log "SMOKE SPAWNER STILL ALIVE?!" || log "SMOKE spawner process has exited"
(nohup ~/throng-smoke/item_watch_b1.sh throng-s20smoke 1.053 0.4 > /dev/null 2>&1 &)
t0=$(date +%s); c=""
while [ -z "$c" ] && [ $(( $(date +%s) - t0 )) -lt 150 ]; do c=$(vget seeds/smoke_s20/run.out | grep "container start" | tail -1); [ -z "$c" ] && sleep 10; done
[ -n "$c" ] && log "SMOKE CAP LINE ($(( $(date +%s) - t0 )) s after the spawn): $(echo $c | cut -c1-160)" || { log "SMOKE NO CAP LINE within ~2.5 min: CHECK"; osascript -e "display notification \"S20 smoke: no cap line\" with title \"THRONG\"" 2>/dev/null; }
echo $t0 > ~/throng-smoke/b1/launch/s20_smoke.t0
cat > ~/throng-backup/logs/active_run <<AR
NAME=s20-smoke-finish
DIR=/Users/overlord/throng-smoke/b1/launch
RESUME=/bin/zsh /Users/overlord/throng-smoke/b1/launch/s20_smoke_finish.sh
PROC=s20_smoke_finish[.]sh
DONE_FILE=$O
DONE_RE=SMOKE DRIVER DONE
AR
log "SMOKE finish-watch placed in the cron slot"
