"""SPK-2 on Modal L4: a small network that SEES the food and picks the word. Learned speakers against speakers trained on DEALT-OUT credit, listener S13;
S11 only scores the finished speakers. Same rules as modal_spk1b.py (pushed SHA, server-side timeout = cap, 1 retry, ledger).

    SPK_APP=throng-spk2 SPK_CAP=0.30 SPK_SHA=<pushed sha> python scripts/modal_spk2.py --run-ids ID,ID,...   [--dry]
Protocol line per run:  RUN-ID: SPK2-<NAME> | seed <S> | recipe spk2-s13-<learn|null>@<first 8 of the trainer sha256> | cap $<C>
At most 4 containers at once (item watch rate = 4 x 1.053). Scoring, after all runs are DONE, as its own app (SPK_APP=throng-spk2s SPK_CAP=0.45):
--run-ids SPK2-SCORES13,SPK2-SCORES11 (recipe spk2-<listener>-score). Verdicts: docs/data/port_w2/v3/spk2/score2.py on the laptop."""
from __future__ import annotations

import os

import modal

SHA = os.environ.get("SPK_SHA", ""); CAP = float(os.environ.get("SPK_CAP", "0.30")); RATE = 1.053; CAP_S = int(CAP / RATE * 3600)   # server-side timeout = cap / hourly rate
LEARNER = "fadf095232e35d5803c7496c1d05bbbb2d9e65de"; REPO = "https://github.com/overlordxrz-source/throng.git"; VOL = "/mnt/runs"
SPK_SHA256 = "afb482cef4f860a5b417eb70af14fd3c002687330d77fb2b1a925942094f9a60"
LISTENER = dict(s13="da12aecdbcff6e8f57f5a4b5544e6632fb11712768b1602638c474a5ef2f8fe1", s11="c7e58809d94e9262feb34560715b8798eadf475a9f9beed1d0c4ca3cb17a867e")
app = modal.App(os.environ.get("SPK_APP", "throng-spk2"))
volume = modal.Volume.from_name("throng-runs-b1")
image = (modal.Image.debian_slim(python_version="3.12").apt_install("git")
         .run_commands(f"git clone {REPO} /root/repo", f"cd /root/repo && git checkout {SHA} && git worktree add /root/w {LEARNER}",
                       f'test "$(git -C /root/repo rev-parse HEAD)" = "{SHA}" && test "$(git -C /root/w rev-parse HEAD)" = "{LEARNER}"')
         .pip_install("jax[cuda12]==0.10.0", "flax==0.12.7", "optax==0.2.8", "numpy==2.5.4")
         .env({"SPK_SHA": SHA, "SPK_CAP": str(CAP)}))
FLAGS = ("--learner ep --slots 96 --shared-tok --hindsight 0.5 --head-own-meal --demonstrator --parent-waits --gate honest --hunger-gate --item-size 0.1 --W 32 "
         "--lookahead 0.25 --la-max 12 --head-relabel-token --d4-side --offset-proj --demo-hearings 2 --no-nav --target-kl 0.015 --mem-any-meal --seed 13 --d-fixed 12 --eval-steps 3000")   # = s.sh; --dset overrides --d-fixed
TRAIN_D, HELD_D = "4,6,8,12", "4,6,8,12,4,6,8,12,7,10"   # held-out: 7 and 10 are 1 bout in 5 of a life of trained distances; only those bouts are read (review, Dec 25)
LEARN, NULL = range(20, 28), range(30, 38)


@app.function(image=image, gpu="L4", cpu=4.0, memory=8192, timeout=CAP_S, retries=modal.Retries(max_retries=1, initial_delay=10.0), volumes={VOL: volume}, max_containers=4)
def run(name: str, seed: int, listener: str, null: int, updates: int = 600) -> str:
    import hashlib
    import json
    import signal
    import subprocess
    import time
    out = f"{VOL}/spk2/{name}"; os.makedirs(out, exist_ok=True); F, led = f"{out}/{name}.npz", f"{out}/ledger.json"
    h = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()  # noqa: E731
    spk = "/root/repo/docs/data/port_w2/v3/spk2/spk2.py"; young = f"{VOL}/seeds/{listener}/{listener}_10e7.params"
    assert h(spk) == SPK_SHA256 and h(young) == LISTENER[listener]
    used = json.load(open(led))["used_s"] if os.path.exists(led) else 0.0; t0 = time.time()
    log = open(f"{out}/run.out", "a"); log.write(f"=== container start {time.strftime('%H:%M:%S')} {name} seed {seed} listener {listener} null {null} cap ${CAP} = {CAP_S}s used {used:.0f}s\n"); log.flush(); volume.commit()
    if os.path.exists(f"{out}/DONE"):
        return f"{name}: already done"
    env = dict(os.environ, PYTHONPATH="/root/w:/root/w/scripts", DEMO_BOUTS="16"); base = f"python {spk} {FLAGS} --init-params {young}".split()

    def go(args, lf):
        p = subprocess.Popen(base + args, cwd="/root/w", env=env, stdout=open(lf, "a"), stderr=subprocess.STDOUT, start_new_session=True)
        while p.poll() is None:
            time.sleep(30); u_ = used + time.time() - t0; json.dump(dict(used_s=u_, cap_s=CAP_S), open(led, "w")); volume.commit()
            if u_ >= CAP_S - 45:
                os.killpg(p.pid, signal.SIGKILL); log.write("=== LEDGER cap time reached\n"); log.flush(); volume.commit(); return 99
        return p.returncode

    def state():
        import numpy as np
        if not os.path.exists(F):
            return 0, None, None
        z = np.load(F, allow_pickle=True); H = list(z["hist"]); f = lambda w: sum(x["nd"] * x["n"] for x in w) / max(sum(x["n"] for x in w), 1)  # noqa: E731
        return int(z["u"]), f(H[-20:]), (f(H[380:400]) if len(H) >= 400 else None)                # the registered window: updates 381-400, whatever a retry resumed from
    json.dump(dict(seed=seed, listener=listener, null=null, trainer=SPK_SHA256[:8], repo_sha=SHA, listener_sha=LISTENER[listener], dset=TRAIN_D, updates=updates, device="modal L4"), open(f"{out}/provenance.json", "w"))
    for target in (updates,):
        while (u := state()[0]) < target:
            rc = go(["--spk", "learn", "--spk-seed", str(seed), "--train-mode", "0", "--permute-adv", str(null), "--updates", str(updates), "--chunk", str(target - u), "--resume", F, "--dset", TRAIN_D, "--spk-lr", "0.03", "--spk-ent", "0.03", "--out", F], f"{out}/{name}.log")
            if rc == 99:
                return f"{name}: cap time reached at {state()[0]}"
            if rc != 0:
                log.write(f"=== exit {rc}\n"); log.close(); volume.commit(); raise RuntimeError(f"{name}: exit {rc} (a retry resumes)")
        u, nd, nd400 = state(); log.write(f"=== {name} u {u} nd(last20) {nd:.3f} {time.strftime('%H:%M:%S')}\n"); log.flush(); volume.commit()
    open(f"{out}/DONE", "w").write(time.strftime("%H:%M:%S")); log.write("=== DONE\n"); log.close(); volume.commit(); return f"{name}: done"



@app.function(image=image, gpu="L4", cpu=4.0, memory=8192, timeout=CAP_S, volumes={VOL: volume}, max_containers=4)
def score(listener: str, names: list) -> str:
    import hashlib
    import json
    import subprocess
    import time
    t0 = time.time(); h = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()  # noqa: E731
    spk = "/root/repo/docs/data/port_w2/v3/spk2/spk2.py"; young = f"{VOL}/seeds/{listener}/{listener}_10e7.params"; assert h(spk) == SPK_SHA256 and h(young) == LISTENER[listener]
    volume.reload(); assert all(os.path.exists(f"{VOL}/spk2/{n}/DONE") for n in names), "a run is not finished"
    out = f"{VOL}/spk2/score_{listener}"; assert not os.path.exists(f"{out}/DONE"), "already scored"; os.makedirs(out, exist_ok=True)
    env = dict(os.environ, PYTHONPATH="/root/w:/root/w/scripts", DEMO_BOUTS="16"); mine = [f"{VOL}/spk2/{n}/{n}.npz" for n in names]; ref = ["unif"] + [f"perm:{i}" for i in range(3)] + [f"rand:{i}" for i in range(60)]
    v = lambda k: [f"{k}:{f}" for f in mine]  # noqa: E731
    jobs = [(f"k{ks}", TRAIN_D, ks, 0, ref + mine) for ks in (40, 41, 42, 43)]                         # the registered score; key sets never used before
    if listener == "s13":
        jobs += [("held44", HELD_D, 44, 0, ref + mine), ("held45", HELD_D, 45, 0, ref + mine), ("top40", TRAIN_D, 40, 0, v("top")), ("top41", TRAIN_D, 41, 0, v("top")),
                 ("sight40", TRAIN_D, 40, 0, v("swap") + v("nodir") + v("nodist")), ("shuffled40", TRAIN_D, 40, 3, mine)]
    rc = []
    for nm, ds, ks, m, tabs in jobs:
        rc.append(subprocess.run(f"python {spk} {FLAGS} --init-params {young} --spk eval --dset {ds} --modes {m} --spk-seed {ks} --table {','.join(tabs)} --out {out}/{nm}.json".split(), cwd="/root/w", env=env, stdout=open(f"{out}/{nm}.log", "w"), stderr=subprocess.STDOUT).returncode); volume.commit()
    json.dump(dict(repo_sha=SHA, listener_sha=LISTENER[listener], trainer=SPK_SHA256[:8]), open(f"{out}/provenance.json", "w"))
    json.dump({n: h(f) for n, f in zip(names, mine)}, open(f"{out}/tables_sha256.json", "w"))
    if any(rc):
        volume.commit(); raise RuntimeError(f"exits {rc}")
    open(f"{out}/DONE", "w").write(f"{time.time() - t0:.0f} s"); volume.commit(); return f"scored {listener}"


if __name__ == "__main__":
    import argparse
    import re
    import sys
    HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import remote_sha  # noqa: E401,E402
    ap = argparse.ArgumentParser(); ap.add_argument("--run-ids", required=True); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    text = open(os.path.join(HERE, "..", "docs", "RESEARCH_PROTOCOL.md")).read(); todo = []; ids = a.run_ids.split(",")
    for i in ids:
        hits = [m for m in re.finditer(r"RUN-ID: (\S+) \| seed (\d+) \| recipe spk2-(s13|s11)-(learn|null|score)@(\S+) \| cap \$([0-9.]+)", text) if m.group(1) == i]
        if len(hits) != 1 or hits[0].group(5) != SPK_SHA256[:8] or abs(float(hits[0].group(6)) - CAP) > 1e-9:
            sys.exit(f"REFUSED: {i!r} registered {len(hits)} times, or with another build or cap. Nothing deployed.")
        todo.append((i.split("-")[1], int(hits[0].group(2)), hits[0].group(3), hits[0].group(4)))
    for n, sd, li, kind in todo:                                            # the name is the folder: it must say what the line says
        if n != (f"SCORE{li.upper()}" if kind == "score" else f"{li.upper()}{kind[0].upper()}{sd}"):
            sys.exit(f"REFUSED: name {n} does not match its line ({li}, {kind}, seed {sd}). Nothing deployed.")
        if kind != "score" and (li != "s13" or sd not in (LEARN if kind == "learn" else NULL)):
            sys.exit(f"REFUSED: {n}: training is registered for S13, seeds 20-27 learned and 30-37 null. Nothing deployed.")
    if len({t[0] for t in todo}) != len(todo):
        sys.exit("REFUSED: two runs share a name. Nothing deployed.")
    why = remote_sha.on_remote(SHA)
    if why:
        sys.exit(f"REFUSED: {why}. Nothing deployed.")
    print(f"{app.name}: {len(todo)} runs, cap ${CAP} each (timeout {CAP_S} s), at most ${CAP * len(todo):.2f}: {todo}", flush=True)
    if a.dry:
        sys.exit(0)
    app.deploy(); f, g = modal.Function.from_name(app.name, "run"), modal.Function.from_name(app.name, "score")
    for n, sd, li, kind in todo:
        c = g.spawn(li, [f"S13{k}{i}" for k, r_ in (("L", LEARN), ("N", NULL)) for i in r_]) if kind == "score" else f.spawn(n, sd, li, int(kind == "null"))
        print(f"SPAWNED {n} call {c.object_id}", flush=True)
