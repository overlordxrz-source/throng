"""Cam Dec 12 ~00:45Z item 1b: LATE-STABILITY RESCUE TEST on Modal L4. Two arms resume S12's 8e7 checkpoint to 1e8:
  R0 = as trained (constant LR 3e-4) + --ppo-diag;  R1 = + --lr-anneal (the registered G2 anneal's own values: t24 from the
  checkpoint's curve = 22,282,240 -> start max(5e7, t24) = 5e7 -> LR 1.380e-4 at 8e7, 8.4e-5 at 9e7, 3.0e-5 at 1e8).
One app per arm (RESCUE_ARM=R0|R1, app throng-rescue-r0|r1), each with its own cap (RESCUE_CAP), server-side timeout =
cap / $1.053 per h, at most 1 retry, in-container ledger. The container trains legs 9e7 and 1e8 (params + checkpoints + log
on the volume), then runs the v3 eval (mode 0, d12, 24k) at 1e8, then 9e7; R0 last re-evaluates S12's original 9e7 params
(positive control, must give .8386). If the cap cuts an eval, the saved params are evaluated on the laptop (labelled so).
Code: throng v3-k2 52d53b6 (SHA-checked clone) + ONE overlaid file, w2/learner_w2_rl2.py from v3-k2-diag 3979abf (adds
--ppo-diag only; sha256-checked at build and in the container). The S12 8e7 checkpoint is sha1-checked before the copy.

    MODAL_PROFILE=bazingagi1 RESCUE_ARM=R0 RESCUE_CAP=1.25 python scripts/modal_spawn_rescue.py --run-id <id>
Copy back:  modal volume get throng-runs-b1 rescue/R0 ~/throng-backup/modal_b1/rescue/
"""
from __future__ import annotations

import os

import modal

K2_SHA = "52d53b6a66e273eefd7acff73b12bb2a2b603d25"
DIAG_SHA = "3979abf5fae90c5ecdc47ba0798f2ca55c3a5fa6"
LEARNER_SHA256 = "42d9b4df0c671fbf3a15b9d9516b488e32819fdc905d7599fdc1de905fd1d6eb"     # w2/learner_w2_rl2.py at 3979abf
CKPT_SHA1 = "37684eb37aef"                                                              # seeds/s12/s12_ckpt_8e7.ckpt (prefix)
ARM = os.environ.get("RESCUE_ARM", "R0")
ARM_EXTRA = {"R0": "", "R1": "--lr-anneal"}[ARM]
RECIPE = f"rescue-{ARM}@{K2_SHA[:7]}+{DIAG_SHA[:7]}"
REPO = "https://github.com/overlordxrz-source/throng.git"
VOL = "/mnt/runs"
HERE = os.path.dirname(os.path.abspath(__file__))
PROTOCOL = os.path.join(os.path.dirname(HERE), "docs", "RESEARCH_PROTOCOL.md")
LEARNER = os.path.expanduser("~/throng-backup/scratch/diagwt/w2/learner_w2_rl2.py")
RATE = 1.053
CAP = float(os.environ.get("RESCUE_CAP", "1.25")); CAP_S = int(CAP / RATE * 3600)
app = modal.App(os.environ.get("RESCUE_APP", f"throng-rescue-{ARM.lower()}"))
volume = modal.Volume.from_name("throng-runs-b1", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12").apt_install("git", "zsh")
         .run_commands(f"git clone {REPO} /root/tt", f"cd /root/tt && git checkout {K2_SHA}", f'cd /root/tt && test "$(git rev-parse HEAD)" = "{K2_SHA}"')
         .pip_install("jax[cuda12]==0.10.0", "flax==0.12.7", "optax==0.2.8", "numpy==2.5.4")
         .add_local_file(LEARNER, "/root/tt/w2/learner_w2_rl2.py", copy=True)
         .run_commands(f'test "$(sha256sum /root/tt/w2/learner_w2_rl2.py | cut -c1-64)" = "{LEARNER_SHA256}"')
         .add_local_file(os.path.join(HERE, "modal_seed", "run_rescue_modal.sh"), "/root/aux/run_rescue_modal.sh", copy=True)
         .env({"RESCUE_CAP": str(CAP), "RESCUE_ARM": ARM}))


@app.function(image=image, gpu="L4", cpu=4.0, memory=8192, timeout=CAP_S, retries=modal.Retries(max_retries=1, initial_delay=10.0),
              volumes={VOL: volume})
def run_arm(arm: str) -> str:
    import hashlib
    import json
    import signal
    import subprocess
    import time
    assert arm == ARM, (arm, ARM)
    os.chdir("/root/tt")
    assert subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() == K2_SHA
    assert hashlib.sha256(open("w2/learner_w2_rl2.py", "rb").read()).hexdigest() == LEARNER_SHA256
    out = f"{VOL}/rescue/{arm}"; os.makedirs(out, exist_ok=True); led = f"{out}/ledger.json"
    if os.path.exists(f"{out}/RESULTS_DONE"):                                # Cam Dec 12 ~07:15Z item 3: a retry exits 0 without work (checked
        return f"{out}: results already exist (RESULTS_DONE); retry skipped"   # before volume.reload or any open of the item's files)
    volume.reload()
    used = json.load(open(led))["used_s"] if os.path.exists(led) else 0.0; remaining = CAP_S - used
    log = open(f"{out}/run.out", "a"); log.write(f"=== container start {time.strftime('%H:%M:%S')} arm {arm} extra '{ARM_EXTRA}' cap ${CAP} = {CAP_S}s used {used:.0f}s remaining {remaining:.0f}s\n"); log.flush()
    if remaining <= 0:
        log.write("=== LEDGER: cap time used up; not starting\n"); log.close(); volume.commit(); return f"{arm}: cap time used up"
    src = f"{VOL}/seeds/s12/s12_ckpt_8e7.ckpt"
    if not os.path.exists(f"{out}/r.ckpt"):                                   # first attempt only; a retry resumes its own checkpoint
        h = hashlib.sha1(open(src, "rb").read()).hexdigest()
        if not h.startswith(CKPT_SHA1):
            log.write(f"=== REFUSED: S12 8e7 checkpoint sha1 {h[:12]} != {CKPT_SHA1}\n"); log.close(); volume.commit(); return f"{arm}: bad checkpoint"
        subprocess.run(["cp", src, f"{out}/r.ckpt"], check=True); log.write(f"=== copied S12 8e7 checkpoint (sha1 {h[:12]})\n"); log.flush()
    smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used", "--format=csv,noheader", "-l", "30"],
                           stdout=open(f"{out}/gpu_util.csv", "a"), stderr=subprocess.STDOUT)
    p = subprocess.Popen(["zsh", "/root/aux/run_rescue_modal.sh"], stdout=log, stderr=subprocess.STDOUT,
                         env=dict(os.environ, ARM=arm, ARM_EXTRA=ARM_EXTRA), start_new_session=True)
    t0 = time.time(); killed = None
    while p.poll() is None:
        time.sleep(10); log.flush(); used_now = used + time.time() - t0
        json.dump(dict(used_s=used_now, cap_s=CAP_S), open(led, "w")); volume.commit()
        if used_now >= CAP_S:
            os.killpg(p.pid, signal.SIGKILL); killed = "LEDGER cap time reached"; break
    p.wait(); smi.kill(); json.dump(dict(used_s=used + time.time() - t0, cap_s=CAP_S), open(led, "w"))
    log.write(f"=== container exit {p.returncode} {killed or ''} {time.strftime('%H:%M:%S')}\n"); log.close(); volume.commit()
    if killed:
        return f"{arm}: {killed}"
    if p.returncode != 0:
        raise RuntimeError(f"{arm}: script exit {p.returncode} (retry resumes from the volume)")
    return f"{arm}: done"


def _registered(run_id: str) -> str:
    """A REAL run needs exactly one protocol line `RUN-ID: <id> | seed 12 | recipe <RECIPE> | cap $<CAP>` registered BEFORE launch."""
    import re
    if not run_id:
        return "no --run-id given"
    pat = re.compile(r"RUN-ID: (\S+) \| seed (\d+) \| recipe (\S+) \| cap \$([0-9.]+)")
    hits = [m for m in pat.finditer(open(PROTOCOL).read()) if m.group(1) == run_id]
    if len(hits) != 1:
        return f"run-id {run_id!r} registered {len(hits)} times in the protocol (need exactly 1)"
    m = hits[0]
    if int(m.group(2)) != 12 or m.group(3) != RECIPE or abs(float(m.group(4)) - CAP) > 1e-9:
        return f"run-id {run_id!r} is registered as seed {m.group(2)} / {m.group(3)} / cap ${m.group(4)}; this launch is seed 12 / {RECIPE} / cap ${CAP}"
    return ""
