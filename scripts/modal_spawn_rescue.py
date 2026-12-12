"""Server-side launch of one rescue arm (Cam Dec 12 ~00:45Z item 1b; deploy + spawn as in modal_spawn_seed.py): the run-id
guard refuses before deploying; the spawner EXITS right after placing the call (no held client).

    MODAL_PROFILE=bazingagi1 RESCUE_ARM=R1 RESCUE_CAP=1.25 python scripts/modal_spawn_rescue.py --run-id <id>
Stop the deployed app afterwards:  modal app stop -y throng-rescue-r1
"""
from __future__ import annotations

import argparse
import os
import sys

import modal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import modal_rescue as R  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--run-id", required=True); a = ap.parse_args()
sys.exit("REFUSED: the rescue image overlays a local learner file, which Cam's Dec 12 rule forbids (images build only from a pushed SHA, no overlays). Rebuild from a pushed SHA before any reuse.")
why = R._registered(a.run_id)
if why:
    sys.exit(f"REFUSED: {why}. Nothing deployed.")
name = R.app.name
print(f"deploying {name}: arm {R.ARM} ('{R.ARM_EXTRA}'), {R.RECIPE}, cap ${R.CAP} (server-side timeout {R.CAP_S} s)", flush=True)
with modal.enable_output():
    R.app.deploy()
call = modal.Function.from_name(name, "run_arm").spawn(R.ARM)
print(f"SPAWNED {name} run_arm call {call.object_id} (run-id {a.run_id})", flush=True)
