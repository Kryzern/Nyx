"""Local-only, read-only run monitor. No browser access to Colab or its credentials."""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parent


def read(path, fallback=None):
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):
        return fallback


def put(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False), encoding="utf8")
    os.replace(tmp, path)


def phase3(results):
    root = results / "nyx_region"
    run_id = read(root / "current.json", {}).get("run_id", "")
    state = None
    if len(run_id) == 32 and all(ch in "0123456789abcdef" for ch in run_id):
        state = read(root / run_id / "status.json")
    if not state:
        stage = read(root / "stage.json")
        state = dict(status="staging" if stage else "idle", stage=stage,
                     ts=stage["ts"] if stage else None)
    now = time.time()
    state["now"] = now
    state["stale"] = state["status"] in ("running","staging") and now-state["ts"]>90
    return state


def phase4(results):
    root = results / "nyx_phase4"
    run_id = read(root / "current.json", {}).get("run_id","")
    state = None
    if len(run_id)==32 and all(ch in "0123456789abcdef" for ch in run_id):
        state = read(root / run_id / "status.json")
        if state:
            state["verified"] = read(root / run_id / "verified.json")
            state["local"] = read(root / run_id / "local.json")
            state["merged"] = read(root / run_id / "merged.json")
            state["release"] = read(root / run_id / "release.json")
            state["artifacts"] = read(root / run_id / "artifacts.json")
            parent = state.get("parent","")
            if len(parent)==32 and all(ch in "0123456789abcdef" for ch in parent):
                state["baseline_merged"] = read(root / parent / "merged.json")
    if not state:
        state = dict(status="idle",phase="No active pilot",ts=None)
    state["preflight"] = read(root / "smoke.json")
    state["bundle"] = read(root / "bundle.json")
    state["now"] = time.time()
    state["stale"] = state["status"]=="running" and state["now"]-state["ts"]>120
    return state


def local_experiment(root):
    key = read(root/"current.json",{}).get("run_id","")
    state = None
    if len(key)==32 and all(c in "0123456789abcdef" for c in key):
        state = read(root/key/"status.json")
    if not state:
        state = dict(status="idle",ts=None)
    state["now"] = time.time()
    state["stale"] = state["status"]=="running" and state["now"]-state["ts"]>180
    return state


def phase5(results):
    return local_experiment(results/"nyx_phase5")


def phase6(results):
    return local_experiment(results/"nyx_phase6")


def phase7(results):
    return local_experiment(results/"nyx_phase7")


def download(folder, name):
    dest = folder / (name + ".part")
    # Time out the CLI independently of the HTTP server, including VPN stalls.
    subprocess.run(["colab", "download", "-s", args.session, f"/content/{folder.name}/{name}",
                    str(dest)], timeout=75, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return dest


def mirror(folder):
    while time.monotonic() < stop_at:
        try:
            tmp = download(folder, "history.json")
            rows = json.loads(tmp.read_bytes())
            last = rows[-1]
            if last["start"] != rows[0]["start"] or last["step"] < rows[0]["step"]:
                raise ValueError("Inconsistent run")
            os.replace(tmp, folder / "history.json")
            saved = read(folder / "saved.json", {})
            for name, key in (("best", "best_step"), ("latest", "checkpoint")):
                step = last[key]
                if not step or saved.get(name) == step:
                    continue
                expected = next(row["sha256"] for row in reversed(rows)
                                if row.get("checkpoint") == step)
                dest = download(folder, name + ".pt")
                if hashlib.sha256(dest.read_bytes()).hexdigest() != expected:
                    # Colab wrote a newer file during transfer. Never publish a mixed pair.
                    print("Checkpoint advanced during sync; refreshing", flush=True)
                    break
                os.replace(dest, folder / (name + ".pt"))
                saved[name] = step
                put(folder / "saved.json", saved)
                print(f"{folder.name}: verified {name} step {step}", flush=True)
            else:
                if last["status"] != "training":
                    return last["status"]
        except Exception as exc:
            print("Sync delayed:", type(exc).__name__, flush=True)
        time.sleep(10)


def evaluate_loop(folder):
    while time.monotonic() < stop_at:
        try:
            saved = read(folder / "saved.json", {}).get("latest")
            local = read(folder / "local.json", {})
            if saved and local.get("step") != saved and time.time() - local.get("ts", 0) > 60:
                with (folder / "evaluate.log").open("ab") as log:
                    subprocess.run([args.python, "-B", str(ROOT / "evaluate.py"), str(folder)],
                                   stdout=log, stderr=log, timeout=180, check=True,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            rows = read(folder / "history.json", [])
            if (rows and rows[-1]["status"] != "training" and rows[-1]["checkpoint"] == local.get("step")
                    and rows[-1]["best_step"] == read(folder / "saved.json", {}).get("best")):
                if not rows[-1]["best_step"]:
                    return
                for test in (["stream", "sandbox", "motion_test"] if args.sandbox else ["stream"]):
                    if read(folder / (test + ".json"), {}).get("step") != rows[-1]["best_step"]:
                        with (folder / (test + ".log")).open("ab") as log:
                            subprocess.run([args.python, "-B", str(ROOT / (test + ".py")), str(folder)],
                                           stdout=log, stderr=log, timeout=300, check=False,
                                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                return
        except Exception as exc:
            print("Local evaluation delayed:", type(exc).__name__, flush=True)
            time.sleep(45)
        time.sleep(5)


def run_queue():
    for run in folders:
        run.mkdir(exist_ok=True)
        threading.Thread(target=evaluate_loop, args=(run,), daemon=True).start()
        saved = read(run / "saved.json", {})
        rows = read(run / "history.json", [])
        if (rows and rows[-1]["status"] in ("finished", "plateau")
                and saved.get("best") == rows[-1]["best_step"]
                and saved.get("latest") == rows[-1]["checkpoint"]
                and all((run / name).is_file() for name in ("best.pt", "latest.pt"))):
            status = rows[-1]["status"]
        else:
            status = mirror(run)
        if status not in ("finished", "plateau"):
            break
        if run != folders[-1] and read(run / "history.json")[-1]["best"] < (.8 if run == folders[0] else .94):
            break


class View(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/api/phase7":
            body, typ = json.dumps(phase7(folders[0].parent)).encode(), "application/json"
        elif url.path == "/api/phase6":
            body, typ = json.dumps(phase6(folders[0].parent)).encode(), "application/json"
        elif url.path == "/api/phase5":
            body, typ = json.dumps(phase5(folders[0].parent)).encode(), "application/json"
        elif url.path == "/api/phase4":
            body, typ = json.dumps(phase4(folders[0].parent)).encode(), "application/json"
        elif url.path == "/api/phase3":
            body, typ = json.dumps(phase3(folders[0].parent)).encode(), "application/json"
        elif url.path == "/api/ground":
            folder = folders[0].parent / "nyx_ground"
            fields = {k: read(folder / (k + ".json")) for k in
                      ("ground", "verified", "release", "apps", "replay", "pending")}
            fields["comparison"] = read(folder.parent / "nyx_attention" / "fusion.json")
            fields["phase3"] = phase3(folder.parent)
            fields["phase4"] = phase4(folder.parent)
            fields["phase5"] = phase5(folder.parent)
            fields["phase6"] = phase6(folder.parent)
            fields["phase7"] = phase7(folder.parent)
            attempts = sorted(folder.glob("planner-*/result.json"))
            if attempts:
                last = read(attempts[-1], {})
                fields["planner"] = {k:last.get(k) for k in ("score","moves","passed")}
            body, typ = json.dumps(dict(now=time.time(), **fields)).encode(), "application/json"
        elif url.path == "/api/status":
            folder = next((f for f in reversed(folders) if (f / "history.json").exists()), folders[0])
            for i, run in enumerate(folders, 1):
                if url.query == f"run={i}" and (run / "history.json").exists():
                    folder = run
            path = folder / "history.json"
            rows = read(path, [])
            state = dict(now=time.time(), synced=path.stat().st_mtime if rows else None,
                         phase3=phase3(folder.parent),
                         phase4=phase4(folder.parent),
                         phase5=phase5(folder.parent),
                         phase6=phase6(folder.parent),
                         phase7=phase7(folder.parent),
                         checkpoint_step=read(folder / "saved.json", {}).get("latest"),
                         history=rows, local=read(folder / "local.json"),
                         run=folders.index(folder) + 1, rate=args.rate, balance=args.balance,
                         available=[i for i, f in enumerate(folders, 1) if (f / "history.json").exists()],
                         stream=read(folder / "stream.json"), motion=read(folder / "motion_test.json"),
                         runs=[{"run":i, "last":(read(f / "history.json", []) or [None])[-1],
                                "saved":read(f / "saved.json", {}), "local":read(f / "local.json")}
                               for i, f in enumerate(folders, 1)],
                         sandbox=read(folder / "sandbox.json"), pilot=read(folders[0] / "local.json"),
                         pilot_test=read(folders[0] / "sandbox.json"))
            body, typ = json.dumps(state).encode(), "application/json"
        elif url.path == "/":
            body, typ = (ROOT / "overview.html").read_bytes(), "text/html"
        elif (url.path == "/detail" and (ROOT / "monitor.html").is_file()
              and b"</html>" in (ROOT / "monitor.html").read_bytes()):
            body, typ = (ROOT / "monitor.html").read_bytes(), "text/html"
        elif url.path.startswith("/fonts/") and url.path.endswith(".woff2"):
            font = (ROOT / "fonts" / Path(url.path).name)
            if not font.is_file():
                self.send_error(404)
                return
            body, typ = font.read_bytes(), "font/woff2"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", typ + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'unsafe-inline'; "
                         "script-src 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *unused):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=ROOT.parent / "results" / "nyx_forge_01")
    parser.add_argument("--python", default=sys.executable, help="Local PyTorch interpreter")
    parser.add_argument("--session", default="nyx-a100")
    parser.add_argument("--follow", action="store_true", help="Follow the robustness and identity stages")
    parser.add_argument("--sandbox", action="store_true", help="Also run the offline Chromium benchmark")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--rate", type=float, default=13.10)
    parser.add_argument("--balance", type=float, default=332.08)
    args = parser.parse_args()
    folders = [args.folder.resolve()]
    stop_at = time.monotonic() + 10 * 3600
    if args.follow:
        folders.append(folders[0].with_name("nyx_forge_02"))
        folders.append(folders[0].with_name("nyx_forge_03"))
    with ThreadingHTTPServer(("127.0.0.1", args.port), View) as server:
        threading.Thread(target=run_queue, daemon=True).start()
        print(f"http://127.0.0.1:{args.port}/", flush=True)
        server.serve_forever()
