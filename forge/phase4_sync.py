"""Read an existing Phase 4 job; never allocate, start, restart or terminate a VM."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

from handoff import call


OUT = Path(__file__).resolve().parents[1]/"results"/"nyx_phase4"
REMOTE = "/content/nyx4/results/nyx_phase4"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def download(session, name, dest):
    tmp = dest.with_suffix(".incoming")
    call("download","-s",session,f"{REMOTE}/{name}",str(tmp),timeout=300)
    return tmp


def sync(session, run_id):
    if not re.fullmatch("[a-f0-9]{32}",run_id):
        raise ValueError("Invalid run ID")
    folder = OUT/run_id
    folder.mkdir(exist_ok=True,parents=True)
    tmp = download(session,run_id+"/status.json",folder/"status.json")
    state = json.loads(tmp.read_bytes())
    prepared = json.loads((OUT/"smoke.json").read_bytes())
    if state["run_id"]!=run_id or state["source"]!=prepared["phase3_sha256"]:
        raise ValueError("Unexpected remote run or Phase 3 source")
    tmp.replace(folder/"status.json")
    marker = OUT/"current.tmp"
    marker.write_text(json.dumps(dict(run_id=run_id)))
    marker.replace(OUT/"current.json")
    print(state["phase"],state["samples"],flush=True)
    for key,meta in state["checkpoints"].items():
        name = meta["file"]
        if key not in ("best","latest") or name not in (key+"-a.pt",key+"-b.pt"):
            raise ValueError("Unexpected checkpoint")
        dest = folder/name
        if dest.is_file() and sha(dest)==meta["sha256"]:
            continue
        tmp = download(session,f"{run_id}/{name}",dest)
        if sha(tmp)!=meta["sha256"]:
            raise IOError("Checkpoint changed during transfer")
        tmp.replace(dest)
        print("Verified",key,meta["step"],flush=True)
    if state["status"]=="complete":
        if set(state["checkpoints"])!={"latest","best"} or state["samples"]!=state["total"]:
            raise ValueError("Incomplete final checkpoint index")
        for report in state["checks"]:
            step = int(report["step"])
            dest = folder/f"dev-{step}.json"
            tmp = download(session,f"{run_id}/{dest.name}",dest)
            records = json.loads(tmp.read_bytes())
            hits = sum(r["box"][0]<=r["xy"][0]<r["box"][2] and
                       r["box"][1]<=r["xy"][1]<r["box"][3] for r in records)
            if not records or hits!=report["hits"] or len(records)!=report["n"]:
                raise ValueError("Development trace mismatch")
            tmp.replace(dest)
    mark = folder/"verified.tmp"
    mark.write_text(json.dumps(dict(run_id=run_id,ts=time.time(),checkpoints=state["checkpoints"])))
    mark.replace(folder/"verified.json")
    return state["status"]


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    parser.add_argument("--session",required=True)
    args = parser.parse_args()
    end = time.monotonic()+3*3600
    while time.monotonic()<end:
        try:
            status = sync(args.session,args.run_id)
            if status!="running":
                raise SystemExit(0 if status=="complete" else 1)
        except (OSError,RuntimeError,subprocess.TimeoutExpired) as exc:
            print("Transfer delayed:",type(exc).__name__,flush=True)
        time.sleep(30)
    raise TimeoutError("Mirror timed out; check VM billing")
