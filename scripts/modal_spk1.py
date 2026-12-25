"""SPK-1 on Modal L4 (owner's yes Dec 25: up to $10 in all, December guard cap 27 -> 40). Same frozen trainer as the laptop
(docs/data/port_w2/v3/spk1/spk1.py, sha256 checked), same settings, same keys; one app per run, deploy + spawn, spawner exits.

    python scripts/modal_spk1.py --run-id SPK1-D1 [--probe]      (needs SPK_APP, SPK_CAP and SPK_SHA in the environment)
Outputs: volume throng-runs-b1, spk1/<NAME>/. Every run needs a protocol line  RUN-ID: <id> | seed <S> | recipe <R> | cap $<C>
with recipe spk1-learn@<first 8 of the trainer sha256> (listener hears), spk1-deaf@<...> (memory wiped)."""
from __future__ import annotations

import os

import modal

SHA = os.environ.get("SPK_SHA", ""); CAP = float(os.environ.get("SPK_CAP", "0.25")); RATE = 1.053; CAP_S = int(CAP / RATE * 3600)   # server-side timeout = cap / hourly rate
LEARNER = "fadf095232e35d5803c7496c1d05bbbb2d9e65de"; REPO = "https://github.com/overlordxrz-source/throng.git"; VOL = "/mnt/runs"
SPK_SHA256 = "088ecb9ef5666ac81fbebc9b40f066f38117cb4b554e9280e97753e2eca98bef"; S13_SHA256 = "da12aecdbcff6e8f57f5a4b5544e6632fb11712768b1602638c474a5ef2f8fe1"
app = modal.App(os.environ.get("SPK_APP", "throng-spk1"))
volume = modal.Volume.from_name("throng-runs-b1")
image = (modal.Image.debian_slim(python_version="3.12").apt_install("git")
         .run_commands(f"git clone {REPO} /root/repo", f"cd /root/repo && git checkout {SHA} && git worktree add /root/w {LEARNER}",
                       f'test "$(git -C /root/repo rev-parse HEAD)" = "{SHA}" && test "$(git -C /root/w rev-parse HEAD)" = "{LEARNER}"')
         .pip_install("jax[cuda12]==0.10.0", "flax==0.12.7", "optax==0.2.8", "numpy==2.5.4")
         .env({"SPK_SHA": SHA, "SPK_CAP": str(CAP)}))
FLAGS = ("--learner ep --slots 96 --shared-tok --hindsight 0.5 --head-own-meal --demonstrator --parent-waits --gate honest --hunger-gate --item-size 0.1 --W 32 "
         "--lookahead 0.25 --la-max 12 --head-relabel-token --d4-side --offset-proj --demo-hearings 2 --no-nav --target-kl 0.015 --mem-any-meal --seed 13 --d-fixed 12 --eval-steps 3000")   # = s.sh


@app.function(image=image, gpu="L4", cpu=4.0, memory=8192, timeout=CAP_S, retries=modal.Retries(max_retries=1, initial_delay=10.0), volumes={VOL: volume})
def run(name: str, seed: int, mode: int, updates: int, probe: bool = False) -> str:
    import hashlib
    import json
    import signal
    import subprocess
    import time
    out = f"{VOL}/spk1/{name}"; os.makedirs(out, exist_ok=True); F, led = f"{out}/{name}.npz", f"{out}/ledger.json"
    h = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()  # noqa: E731
    spk = "/root/repo/docs/data/port_w2/v3/spk1/spk1.py"; young = f"{VOL}/seeds/s13/s13_10e7.params"
    assert h(spk) == SPK_SHA256 and h(young) == S13_SHA256
    used = json.load(open(led))["used_s"] if os.path.exists(led) else 0.0; t0 = time.time()
    log = open(f"{out}/run.out", "a"); log.write(f"=== container start {time.strftime('%H:%M:%S')} {name} seed {seed} mode {mode} cap ${CAP} = {CAP_S}s used {used:.0f}s\n"); log.flush(); volume.commit()
    if os.path.exists(f"{out}/DONE"):
        return f"{name}: already done"
    env = dict(os.environ, PYTHONPATH="/root/w:/root/w/scripts", DEMO_BOUTS="16"); base = f"python {spk} {FLAGS} --init-params {young}".split()

    def go(args, lf):
        p = subprocess.Popen(base + args, cwd="/root/w", env=env, stdout=open(lf, "a"), stderr=subprocess.STDOUT, start_new_session=True)
        while p.poll() is None:
            time.sleep(10); u_ = used + time.time() - t0; json.dump(dict(used_s=u_, cap_s=CAP_S), open(led, "w")); volume.commit()
            if u_ >= CAP_S - 20:
                os.killpg(p.pid, signal.SIGKILL); log.write("=== LEDGER cap time reached\n"); log.flush(); volume.commit(); return 99
        return p.returncode

    def state():
        import numpy as np
        if not os.path.exists(F):
            return 0, None, None
        z = np.load(F, allow_pickle=True); H = list(z["hist"]); f = lambda w: sum(x["nd"] * x["n"] for x in w) / max(sum(x["n"] for x in w), 1)  # noqa: E731
        return int(z["u"]), f(H[-20:]), (f(H[380:400]) if len(H) >= 400 else None)                # the registered window: updates 381-400, whatever a retry resumed from
    if probe:                                                                   # device check: a one-to-one code and uniform calls must land on the laptop's reference values; k = 0 gives no gradient; then the speed
        r = [go(["--spk", "eval", "--table", "perm:0,unif", "--modes", "0,3", "--out", f"{out}/ref.json"], f"{out}/ref.log"), go(["--k-kin", "0", "--updates", "2", "--out", f"{out}/k0.npz"], f"{out}/k0.log"),
             go(["--spk-seed", "99", "--updates", "10", "--spk-lr", "0.1", "--spk-ent", "0.003", "--out", F], f"{out}/{name}.log")]
        log.write(f"=== PROBE exits {r} {time.time() - t0:.0f}s\n"); log.close(); volume.commit(); return f"probe {r}"
    json.dump(dict(seed=seed, mode=mode, trainer=SPK_SHA256[:8], updates=updates, device="modal L4"), open(f"{out}/provenance.json", "w"))
    for target in ([400, updates] if mode == 0 else [updates]):
        while (u := state()[0]) < target:
            rc = go(["--spk", "learn", "--spk-seed", str(seed), "--train-mode", str(mode), "--updates", str(updates), "--chunk", str(target - u), "--resume", F, "--spk-lr", "0.1", "--spk-ent", "0.003", "--out", F], f"{out}/{name}.log")
            if rc == 99:
                return f"{name}: cap time reached at {state()[0]}"
            if rc != 0:
                log.write(f"=== exit {rc}\n"); log.close(); volume.commit(); raise RuntimeError(f"{name}: exit {rc} (a retry resumes)")
        u, nd, nd400 = state(); log.write(f"=== {name} u {u} nd(last20) {nd:.3f} {time.strftime('%H:%M:%S')}\n"); log.flush(); volume.commit()
        if target == 400 and updates > 400 and nd400 <= .20:
            log.write(f"=== {name} FUTILITY STOP at 400\n"); break
    open(f"{out}/DONE", "w").write(time.strftime("%H:%M:%S")); log.write("=== DONE\n"); log.close(); volume.commit(); return f"{name}: done"


if __name__ == "__main__":
    import argparse
    import re
    import sys
    HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import remote_sha  # noqa: E401,E402
    ap = argparse.ArgumentParser(); ap.add_argument("--run-id", required=True); ap.add_argument("--probe", action="store_true"); a = ap.parse_args()
    hits = [m for m in re.finditer(r"RUN-ID: (\S+) \| seed (\d+) \| recipe spk1-(learn|deaf|probe)@(\S+) \| cap \$([0-9.]+)", open(os.path.join(HERE, "..", "docs", "RESEARCH_PROTOCOL.md")).read()) if m.group(1) == a.run_id]
    if len(hits) != 1:
        sys.exit(f"REFUSED: run-id {a.run_id!r} registered {len(hits)} times. Nothing deployed.")
    m = hits[0]; kind = m.group(3)
    if m.group(4) != SPK_SHA256[:8] or abs(float(m.group(5)) - CAP) > 1e-9 or (kind == "probe") != a.probe:
        sys.exit(f"REFUSED: registered as {m.group(0)}; this launch has build {SPK_SHA256[:8]}, cap ${CAP}, probe {a.probe}. Nothing deployed.")
    why = remote_sha.on_remote(SHA)
    if why:
        sys.exit(f"REFUSED: {why}. Nothing deployed.")
    print(f"deploying {app.name}: {m.group(0)} (server-side timeout {CAP_S} s)", flush=True)
    app.deploy(); c = modal.Function.from_name(app.name, "run").spawn(a.run_id.split("-")[1], int(m.group(2)), 4 if kind == "deaf" else 0, 600, a.probe)
    print(f"SPAWNED {app.name} call {c.object_id} (run-id {a.run_id})", flush=True)
