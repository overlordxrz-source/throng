"""Cam Dec 12 ~07:15Z NEW STANDING RULE: a Modal image builds only from a SHA that exists on the remote. No local overlays.
on_remote(sha) fetches origin and returns '' if some remote branch contains sha, else the reason (spawners refuse on it)."""
import subprocess

REPO_DIR = "/Users/overlord/CascadeProjects/throng"


def on_remote(sha: str) -> str:
    f = subprocess.run(["git", "-C", REPO_DIR, "fetch", "-q", "origin"], capture_output=True, text=True, timeout=120)
    if f.returncode != 0:
        return f"git fetch origin failed: {f.stderr.strip()[:200]}"
    r = subprocess.run(["git", "-C", REPO_DIR, "branch", "-r", "--contains", sha], capture_output=True, text=True)
    heads = [h.strip() for h in r.stdout.splitlines() if h.strip()]
    return "" if r.returncode == 0 and heads else f"SHA {sha[:7]} is on no remote branch (push it first; Cam Dec 12 rule)"
