#!/bin/zsh
# Restartable finish-watch for S20-SMOKE-B: waits for seeds/smoke_s20/smoke_chain.out (or the chain's server timeout
# window, or the app gone with no line), logs it, stops the deployed app, copies the run files back.
export MODAL_PROFILE=bazingagi1; M=/Users/overlord/.venv/bin/modal; O=~/throng-smoke/b1/launch/s20_smoke.out
log() { echo "$(date '+%b %d %H:%M:%S') $*" >> $O; }; vget() { (cd /tmp && $M volume get throng-runs-b1 $1 - 2>/dev/null) }
grep -q "SMOKE DRIVER DONE" $O 2>/dev/null && exit 0
log "SMOKE finish-watch (re)started"; t0=$(cat ~/throng-smoke/b1/launch/s20_smoke.t0); gone=0; DL=$(( 3 * 1368 + 900 + 600 ))
while true; do s=$(vget seeds/smoke_s20/smoke_chain.out); [ -n "$s" ] && { log "SMOKE LINE: $s"; break; }
  live=$($M app list --json 2>/dev/null | python3 -c "import json,sys
try: d=json.load(sys.stdin)
except Exception: d=[]
print(sum(1 for x in d if x.get('description')=='throng-s20smoke' and x.get('state')!='stopped' and str(x.get('tasks'))!='0'))")
  [ "$live" = 0 ] && gone=$((gone+1)) || gone=0
  [ $gone -ge 4 ] && { log "SMOKE: no running task for 4 polls and no chain line: $(vget seeds/smoke_s20/run.out | tail -4 | tr '\n' ' ' | cut -c1-600)"; break; }
  [ $(( $(date +%s) - t0 )) -gt $DL ] && { log "SMOKE: past the chain's timeout window ($DL s) with no line"; break; }
  sleep 60; done
$M app stop -y throng-s20smoke >> $O 2>&1; log "SMOKE app stop requested"
D=/Users/overlord/CascadeProjects/throng/docs/data/port_w2/v3/s20b/smoke; mkdir -p $D
for f in run.out smoke_chain.out s14.log ledger.json; do vget seeds/smoke_s20/$f > $D/$f; done
(cd /tmp && $M volume ls throng-runs-b1 seeds/smoke_s20) > $D/volume_ls.txt 2>&1
for f in $(grep -oE '[^/ ]+\.json$' $D/volume_ls.txt | sort -u); do vget seeds/smoke_s20/$f > $D/$f; done
log "SMOKE files copied to $D; SMOKE DRIVER DONE"; osascript -e 'display notification "S20 smoke finished" with title "THRONG"' 2>/dev/null
