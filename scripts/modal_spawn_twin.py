"""Server-side launch for the twin (Cam Dec 10 ~01:20Z item 3b, FAIL route). The Dec 10 client-kill test showed that
`modal run --detach` does NOT survive the local client's death: the container died ~100 s after kill -9 and the app
stopped ~170 s after it (as on Nov 25). This launcher DEPLOYS the app (scripts/modal_twin.py, same image, same function:
legs, retry, ledger, server timeout and life eval all run in the container) and SPAWNS one call, so nothing on the
laptop orchestrates anything.

    # real run (refuses unless --run-id matches one registered protocol line at this SEED_CAP / TW_SHA):
    MODAL_PROFILE=bazingagi1 TW_APP=throng-twk2 SEED_CAP=1.5 TW_SHA=<40> python scripts/modal_spawn_twin.py --run-id TWIN-K2
    # client-kill test (tiny legs under /twin/killtest_<tag>; --wait blocks on the call so the client can be kill -9'd):
    MODAL_PROFILE=bazingagi1 TW_APP=throng-twkill2 SEED_CAP=0.07 TW_SHA=<40> python scripts/modal_spawn_twin.py --killtest <tag> --wait
Stop the deployed app afterwards:  modal app stop -y <TW_APP>
"""
from __future__ import annotations

import argparse
import os
import sys

import modal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import modal_twin as T  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run-id", default=""); ap.add_argument("--killtest", default=""); ap.add_argument("--wait", action="store_true")
ap.add_argument("--legstep", default="163840"); ap.add_argument("--nleg", default="2")
a = ap.parse_args()
if len(T.SHA) != 40:
    sys.exit("REFUSED: TW_SHA is not a full commit SHA. Nothing deployed.")
import remote_sha  # noqa: E402
why_r = remote_sha.on_remote(T.SHA)                                         # Cam Dec 12 standing rule: images build only from a pushed SHA
if why_r:
    sys.exit(f"REFUSED: {why_r}. Nothing deployed.")
if a.killtest:
    env = dict(LEGSTEP=a.legstep, NLEG=a.nleg, CHUNK="3000", OUTTAG=f"killtest_{a.killtest}")
else:
    why = T._registered(a.run_id)
    if why:
        sys.exit(f"REFUSED: {why}. Nothing deployed.")
    env = {}
name = T.app.name
print(f"deploying {name}: {T.RECIPE}, cap ${T.CAP} (server-side timeout {T.CAP_S} s), env {env}", flush=True)
with modal.enable_output():
    T.app.deploy()
fn = modal.Function.from_name(name, "run_twin")
call = fn.spawn(env)
print(f"SPAWNED {name} run_twin call {call.object_id} ({'killtest ' + a.killtest if a.killtest else 'run-id ' + a.run_id})", flush=True)
if a.wait:
    print(call.get(), flush=True)
