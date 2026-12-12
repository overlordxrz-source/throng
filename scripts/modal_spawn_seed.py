"""Server-side launch for a learner seed (Cam Dec 10 ~01:20Z item 3b, FAIL route; see modal_spawn_twin.py for why).
DEPLOYS scripts/modal_seeds.py's app (same image and run_seed function: legs, retry, ledger, server timeout and the v3
verdict all run in the container) and SPAWNS one call. The run-id guard is unchanged (refuses before deploying).

    MODAL_PROFILE=bazingagi1 SEED_VARIANT=f3k2 SEED_APP=throng-f3k2s11 SEED_CAP=6.0 python scripts/modal_spawn_seed.py --seed 11 --run-id F3K2-S11-C6
Stop the deployed app afterwards:  modal app stop -y <SEED_APP>
"""
from __future__ import annotations

import argparse
import os
import sys

import modal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import modal_seeds as S  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True); ap.add_argument("--run-id", required=True); ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()
why = S._registered(a.run_id, a.seed)
if why:
    sys.exit(f"REFUSED: {why}. Nothing deployed.")
import remote_sha  # noqa: E402
why = remote_sha.on_remote(S.SHA)                                     # Cam Dec 12 standing rule: images build only from a pushed SHA
if why:
    sys.exit(f"REFUSED: {why}. Nothing deployed.")
name = S.app.name
print(f"deploying {name}: seed {a.seed}, {S.RECIPE}, cap ${S.CAP} (server-side timeout {S.CAP_S} s), env {S.VARIANT_ENV}", flush=True)
with modal.enable_output():
    S.app.deploy()
if a.smoke:                                                                  # server-side smoke chain (kill, resume, retry-skip)
    env = {**S.SMOKE_ENV, **S.VARIANT_ENV, "OUTTAG": f"smoke_{S.VARIANT}", "V3_KS": "1 2 2", "V3_ES": "3000", "TWIN_FILE": "/mnt/runs/oracle/o0/tw_eval_d12.json"}
    call = modal.Function.from_name(name, "smoke_chain").spawn(a.seed, env)
else:
    call = modal.Function.from_name(name, "run_seed").spawn(a.seed, S.VARIANT_ENV)
print(f"SPAWNED {name} {'smoke_chain' if a.smoke else 'run_seed'} call {call.object_id} (run-id {a.run_id})", flush=True)
