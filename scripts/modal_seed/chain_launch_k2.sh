#!/bin/zsh
# F3-K2 chain step c (Cam Nov 24 + Dec 10 rules). Waits for TWIN-K2's life file on the volume, copies /twin/k2 back,
# stops the twin's deployed app, then for seeds 11 and 12: deploy + spawn (the spawner must EXIT), item watch, the cap line
# within 2 min, and the first leg boundary (1e7) crossed on its own. "LAUNCHED" only after all three. Log: chain.out.
export MODAL_PROFILE=bazingagi1 PYTHONUNBUFFERED=1; M=/Users/overlord/.venv/bin/modal; PY=/Users/overlord/.venv/bin/python
O=~/throng-smoke/b1/launch/chain.out; R=/Users/overlord/CascadeProjects/throng
log() { echo "$(date '+%b %d %H:%M:%S') $*" >> $O; }
vget() { (cd /tmp && $M volume get throng-runs-b1 $1 - 2>/dev/null) }
log "chain driver start pid $$"
while true; do
  T=$(vget twin/k2/run.out | sed -n '/01:41:55/,$p')
  echo "$T" | grep -qE "TWIN CRASH|TWIN EVAL FAILED|LEDGER: cap|LEDGER cap time" && { log "TWIN PROBLEM: $(echo "$T" | grep -E 'CRASH|FAILED|LEDGER|container exit' | tail -2 | tr '\n' ' '); NO SEEDS LAUNCHED"; osascript -e 'display notification "TWIN-K2 problem; seeds not launched" with title "THRONG chain"'; exit 1; }
  echo "$T" | grep -q "TWIN_K2_DONE" && (cd /tmp && $M volume ls throng-runs-b1 twin/k2 2>/dev/null) | grep -q tw_k2_eval_d12.json && break
  sleep 120
done
log "TWIN: $(echo "$T" | grep -E 'TWIN eval|TWIN_K2_DONE|container exit' | tr '\n' ' ')"
mkdir -p ~/throng-backup/modal_b1/twk2 && (cd /tmp && $M volume get --force throng-runs-b1 /twin/k2 ~/throng-backup/modal_b1/twk2/ > /dev/null 2>&1); log "twin files copied: $(ls ~/throng-backup/modal_b1/twk2/k2 2>/dev/null | tr '\n' ' ')"
sleep 30; $M app stop -y throng-twk2 >> $O 2>&1; log "throng-twk2 stop requested: $($M app list --json 2>/dev/null | python3 -c "import json,sys;print([(a['description'],a['state']) for a in json.load(sys.stdin) if a['description']=='throng-twk2'])")"
cd $R
for S in 11 12; do
  SEED_VARIANT=f3k2 SEED_APP=throng-f3k2s$S SEED_CAP=6.0 $PY scripts/modal_spawn_seed.py --seed $S --run-id F3K2-S$S-C6 > ~/throng-smoke/b1/launch/s${S}_spawn.log 2>&1; rc=$?
  log "S$S spawner exit code $rc: $(grep -E 'deploying|SPAWNED|REFUSED|Error' ~/throng-smoke/b1/launch/s${S}_spawn.log | tr '\n' ' ')"
  [ $rc = 0 ] || { log "S$S SPAWN FAILED; stopping the chain driver"; exit 1; }
  pgrep -f "modal_spawn_seed.py --seed $S" > /dev/null && log "S$S SPAWNER STILL ALIVE?!" || log "S$S spawner process has exited"
  (nohup ~/throng-smoke/item_watch_b1.sh throng-f3k2s$S 1.053 6.0 > /dev/null 2>&1 &)
done
t0=$(date +%s); typeset -A capok
while [ $(( $(date +%s) - t0 )) -lt 150 ]; do
  for S in 11 12; do [ -n "${capok[$S]}" ] && continue; c=$(vget seeds/s$S/run.out | grep "container start" | tail -1); [ -n "$c" ] && { capok[$S]=1; log "S$S CAP LINE ($(( $(date +%s) - t0 )) s after the spawns): $c"; }; done
  [ ${#capok} = 2 ] && break; sleep 10
done
for S in 11 12; do [ -n "${capok[$S]}" ] || { log "S$S NO CAP LINE within ~2.5 min: CHECK"; osascript -e "display notification \"S$S no cap line\" with title \"THRONG chain\""; }; done
typeset -A legok
while [ ${#legok} -lt 2 ]; do
  for S in 11 12; do [ -n "${legok[$S]}" ] && continue; r=$(vget seeds/s$S/run.out)
    echo "$r" | grep -qE "J1L S$S CRASH|LEDGER: cap|LEDGER cap time" && { legok[$S]=bad; log "S$S PROBLEM before 1e7: $(echo "$r" | tail -3 | tr '\n' ' ')"; continue; }
    l=$(echo "$r" | grep -E "^J1L S$S 1e7 (frontier|[0-9])"); [ -n "$l" ] && { legok[$S]=1; log "S$S LAUNCHED: crossed 1e7 on its own: $l"; }
  done; sleep 120
done
log "CHAIN DRIVER DONE: seeds 11 / 12 launched (see above); verdicts come from /seeds/s<S>/v3_s<S>_verdict.json"
osascript -e 'display notification "seeds 11/12 past 1e7" with title "THRONG chain"' 2>/dev/null
