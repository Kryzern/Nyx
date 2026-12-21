"""Single-run Phase 4B mirror. Release only the explicitly named, verified assignment."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

from handoff import call
from phase4_sync import OUT, download, sha, sync


def atomic(folder,name,data):
    tmp = folder/(name+".tmp")
    tmp.write_text(json.dumps(data,allow_nan=False))
    tmp.replace(folder/name)


def validate(folder, state):
    if (state["status"]!="complete" or state["run_id"]!=folder.name or
            state["experiment"]!="phase4b" or state["total"]!=state["samples"] or
            not state["checks"] or state["samples"]!=4*state["screens"]):
        raise ValueError("Incomplete 4B run")
    parent = json.loads((OUT/state["parent"]/"verified.json").read_bytes())
    if (parent["checkpoints"]["best"]["sha256"]!=state["parent_sha256"] or
            state["results"]["dev"]!=max(state["checks"],key=lambda r:r["hits"])):
        raise ValueError("Unexpected parent or dev selection")
    verified = json.loads((folder/"verified.json").read_bytes())
    if verified["run_id"]!=folder.name or verified["checkpoints"]!=state["checkpoints"]:
        raise ValueError("Mirror not current")
    for key,step in [("best",state["results"]["dev"]["step"]),("latest",state["step"])]:
        meta = state["checkpoints"][key]
        if step!=meta["step"] or sha(folder/meta["file"])!=meta["sha256"]:
            raise ValueError("Invalid checkpoint")
    dev = json.loads((OUT.parent/"nyx_ground/splits.json").read_bytes())["dev"]
    for report in state["checks"]:
        rows = json.loads((folder/f"dev-{report['step']}.json").read_bytes())
        hits = 0
        for (image,label,box),row in zip(dev,rows,strict=True):
            if (image,label,box)!=(row["image"],row["label"],row["box"]):
                raise ValueError("Changed dev split")
            x,y = row["xy"]
            hits+=box[0]<=x<box[2] and box[1]<=y<box[3]
        if hits!=report["hits"] or len(rows)!=report["n"]:
            raise ValueError("Inconsistent dev score")


def remote_manifest(session,run_id):
    code = f"""
import json,hashlib,pathlib
root=pathlib.Path('/content/nyx4')
out=root/'results/nyx_phase4'
folder=out/{run_id!r}
assert json.loads((out/'current.json').read_bytes())['run_id']==folder.name
assert (root/'gate4b.log').read_text().strip()=='EXIT 0'
assert not any((f/'HOLD').exists() for f in (root,out,folder))
def file_hash(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
files={{p.name:file_hash(p) for p in folder.iterdir() if p.is_file()}}
for name in ['gate4b.log','train4b.log','groundcua.log']:
    files[name]=file_hash(root/name)
    if not (folder/name).exists():(folder/name).write_bytes((root/name).read_bytes())
print('ARTIFACTS',json.dumps(files))
"""
    result = call("exec","-s",session,"--timeout","60",code=code,timeout=90)
    line = next((s for s in result.splitlines() if s.startswith("ARTIFACTS ")),None)
    if not line:
        raise RuntimeError("Remote verification pending")
    return json.loads(line.split(" ",1)[1])


def finalize(session,folder,state):
    validate(folder,state)
    files = remote_manifest(session,folder.name)
    expected = {"status.json","mixture.json","train4b.log","gate4b.log","groundcua.log"}
    expected.update(meta["file"] for meta in state["checkpoints"].values())
    expected.update(f"dev-{r['step']}.json" for r in state["checks"])
    if not expected<=files.keys() or set(files)-expected-{"best-a.pt","best-b.pt","latest-a.pt","latest-b.pt"}:
        raise ValueError("Unexpected final inventory")
    for name,digest in files.items():
        path = folder/name
        if not path.is_file() or sha(path)!=digest:
            tmp = download(session,folder.name+"/"+name,path)
            if sha(tmp)!=digest:
                raise IOError("Artifact mismatch: "+name)
            tmp.replace(path)
    if sha(folder/"mixture.json")!=state["mixture_sha256"]:
        raise ValueError("Mixture manifest mismatch")
    validate(folder,state)
    atomic(folder,"artifacts.json",dict(run_id=folder.name,files=files,ts=time.time()))
    return files


def idle(session,folder,files):
    probe = Path(__file__).with_name("idle_gpu.py").read_text()
    probe += f"""
import hashlib
root=Path('/content/nyx4')
out=root/'results/nyx_phase4'
folder=out/{folder.name!r}
assert json.loads((out/'current.json').read_bytes())['run_id']==folder.name
for name,expected in {files!r}.items():
    with (folder/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==expected
samples=[]
for i in range(3):
    if i:time.sleep(3)
    samples.append(gpu_sample())
if idle(samples,os.getpid()) and not any((f/'HOLD').exists() for f in (root,out,folder)):
    print('NYX_IDLE',folder.name)
"""
    result = call("exec","-s",session,"--timeout","60",code="exec("+repr(probe)+",{})\n",timeout=90)
    return "NYX_IDLE "+folder.name in result.splitlines()


def watch(args):
    if not re.fullmatch("[0-9a-f]{32}",args.run_id):
        raise ValueError("Bad run ID")
    folder = OUT/args.run_id
    folder.mkdir(exist_ok=True)
    lock = folder/"handoff.lock"
    with lock.open("x") as f:
        f.write(str(time.time()))
    try:
        if (folder/"release.json").exists():
            raise RuntimeError("Already requested release")
        files = None
        while time.time()<args.until:
            try:
                if files is None:
                    status = sync(args.session,args.run_id)
                    if status not in ("running","complete"):
                        raise ValueError("Training stopped before completion")
                    if status=="complete":
                        state = json.loads((folder/"status.json").read_bytes())
                        files = finalize(args.session,folder,state)
                        print("Verified complete inventory",len(files),flush=True)
                if files:
                    if not args.release_endpoint:
                        return
                    holds = [p/"HOLD" for p in (OUT,folder,OUT.parent/"nyx_ground")]
                    if not any(p.exists() for p in holds) and idle(args.session,folder,files):
                        sessions = call("sessions")
                        match = f"[{args.session}] {args.release_endpoint} |"
                        if not any(line.startswith(match) for line in sessions.splitlines()):
                            raise ValueError("Assigned VM changed")
                        if (not any(p.exists() for p in holds) and
                                all(sha(folder/name)==h for name,h in files.items())):
                            break
            except (OSError,RuntimeError,subprocess.TimeoutExpired) as exc:
                print("Retry mirror or idle check",type(exc).__name__,flush=True)
            time.sleep(22)
        else:
            raise TimeoutError("Check VM billing immediately")
        atomic(folder,"release.json",dict(status="requested",ts=time.time(),run_id=folder.name))
        call("stop","-s",args.session,timeout=90)
        for _ in range(6):
            usage = call("usage")
            if "Active assignments: 0" in usage and "Usage rate: 0.00/hr" in usage:
                atomic(folder,"release.json",dict(status="released",ts=time.time(),run_id=folder.name))
                print(usage,flush=True)
                return
            time.sleep(5)
        raise RuntimeError("Release requested; confirm billing manually")
    finally:
        lock.unlink()


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    parser.add_argument("--session",required=True)
    parser.add_argument("--until",type=float,required=True)
    parser.add_argument("--release-endpoint")
    watch(parser.parse_args())
