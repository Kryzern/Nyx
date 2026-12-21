"""Local Stage 2 mirror. Never creates or reconnects a runtime."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


OUTPUT = Path(__file__).resolve().parents[1] / "results" / "nyx_ground"
FILES = {"best.pt", "latest.pt", "splits.json", "dev_base.json", "test_base.json", "test_pred.json"}
SESSION = "nyx-a100"


def call(*args, code=None, timeout=120):
    p = subprocess.run(["colab", *args], input=code, text=True, capture_output=True, timeout=timeout,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if p.returncode:
        raise RuntimeError("CLI temporarily unavailable")
    return p.stdout


def read_remote(name):
    dest = OUTPUT / (name+".part")
    call("download", "-s", SESSION, "/content/nyx_ground/"+name, str(dest))
    return dest


def atomic(name, obj):
    path = OUTPUT / (name+".tmp")
    path.write_text(json.dumps(obj, allow_nan=False), encoding="utf8")
    path.replace(OUTPUT / name)


def verify(path, expected):
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected


def sync(run_id):
    remote = read_remote("ground.json")
    state = json.loads(remote.read_bytes())
    if state["run_id"] != run_id or not set(state["files"]).issubset(FILES):
        raise ValueError("Unexpected run or artifact")
    remote.replace(OUTPUT / "ground.json")
    for name, sha in state["files"].items():
        if not verify(OUTPUT / name, sha):
            dest = read_remote(name)
            if not verify(dest, sha):
                raise IOError("Checkpoint changed during download")
            dest.replace(OUTPUT / name)
            print("verified", name, sha[:12], flush=True)
    atomic("verified.json", {"run_id":run_id, "files":state["files"], "ts":time.time(),
                             "best_step":state.get("best_step"), "samples":state["samples"]})
    return state


def validate(state):
    if state["status"] != "complete" or set(state["files"]) != FILES:
        return False
    for name, sha in state["files"].items():
        if not verify(OUTPUT / name, sha):
            return False
    splits = json.loads((OUTPUT/"splits.json").read_bytes())
    baseline = json.loads((OUTPUT/"test_base.json").read_bytes())
    predictions = json.loads((OUTPUT/"test_pred.json").read_bytes())
    if not len(baseline) == len(predictions) == len(splits["test"]) > 0:
        return False
    for i, score in enumerate(state["test_scores"]):
        hits = 0
        for (_, _, (l,t,r,b)), pred in zip(splits["test"], predictions, strict=True):
            x, y, _ = pred[i]
            hits += int(l <= x < r and t <= y < b)
        if abs(hits/len(predictions) - score) > 1e-6:
            return False
    return True


def release_ready(state):
    # Match the immutable run marker and its results, not just a reusable session alias.
    probe = Path(__file__).with_name("idle_gpu.py").read_text(encoding="utf8")
    code = "exec(" + repr(probe + "\ncheck()\n") + ", {})\n"
    result = call("exec", "-s", SESSION, "--timeout", "30", code=code)
    marker = f"NYX_FINISHED {state['run_id']} {state['files']['best.pt']}"
    return marker in result.splitlines()


def watch(run_id, release):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT / "release.json").exists():
        raise RuntimeError("Release already requested; inspect release.json")
    until = time.monotonic()+10*3600
    while time.monotonic() < until:
        try:
            state = sync(run_id)
            print(state["phase"], state["samples"], flush=True)
            if state["status"] == "failed":
                print("Training failed; intervention required. VM not released.", flush=True)
                return 1
            if validate(state):
                if not release:
                    return 0
                if not (OUTPUT/"HOLD").exists():
                    if release_ready(state) and not (OUTPUT/"HOLD").exists():
                        break
                    print("Verified run waiting for an idle GPU and matching VM", flush=True)
                    atomic("pending.json", dict(run_id=run_id, ts=time.time(),
                                                reason="GPU not confirmed idle or VM mismatch"))
        except (KeyError, OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            print("Sync delayed:", type(exc).__name__, flush=True)
        time.sleep(35)
    else:
        return 1
    atomic("release.json", dict(run_id=run_id, status="requested", ts=time.time()))
    result = call("stop", "-s", SESSION)
    status = "released" if "Session terminated." in result else "unconfirmed"
    atomic("release.json", dict(run_id=run_id, status=status, ts=time.time()))
    print(status, flush=True)
    return int(status != "released")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run_id")
    p.add_argument("--release-after-verified", action="store_true")
    args = p.parse_args()
    raise SystemExit(watch(args.run_id, args.release_after_verified))
