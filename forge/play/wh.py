"""WebHarbor's 153 copies of real sites as practice, without Docker. Every try gets its own fresh copy of the site.
  python wh.py prepare        unpack the packs and do the few build steps their Dockerfile asks for
  python wh.py check [site..] does every site start and show its first page?
WebHarbor: github.com/aiming-lab/WebHarbor (arXiv 2611.03634). Stays on this PC: it names no licence."""
import concurrent.futures, itertools, json, os, pathlib, re, shutil, socket, sqlite3, subprocess, sys, tarfile, tempfile, time, urllib.request
import _winapi

ROOT = pathlib.Path("E:/webharbor")
SITES, PY, HIDE = ROOT/"repo/sites", str(ROOT/"venv/Scripts/python.exe"), 0x08000000 | 0x4000
LINUX, BUILD = ROOT/"linux", ROOT/"build"
LOCKS = '''"""Linux lets you delete or replace a database that is still open; Windows does not. Close it first."""
import gc, os, sqlite3, tempfile, weakref
OPEN, real = weakref.WeakSet(), sqlite3.connect
class Known(sqlite3.Connection): pass
def connect(*a, **k):
    k.setdefault("factory", Known)
    c = real(*a, **k)
    OPEN.add(c)
    return c
sqlite3.connect = sqlite3.dbapi2.connect = connect
def freed(f):
    def g(*a, **k):
        try:
            return f(*a, **k)
        except PermissionError:
            gc.collect()
            for c in list(OPEN):
                c.close()
            return f(*a, **k)
    return g
for n in ("unlink", "remove", "replace", "rename"):
    setattr(os, n, freed(getattr(os, n)))
'''
RUNS, LINKED = pathlib.Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir()))/"nyx_play/sites", ("static",)                     # big, never written to: shared between the copies


def order():
    return re.search(r"^SITES=\(([^)]*)\)", (ROOT/"repo/websyn_start.sh").read_text(), re.M)[1].split()


def tasks(split="train"):
    """[(site, number)]: `train` are the 2,288 they set aside for training; the rest is never trained on."""
    reg = json.loads((ROOT/"tasks/registry.json").read_text("utf8"))
    reg = reg if isinstance(reg, list) else reg["datasets"]
    names = [str(t.get("name")) if isinstance(t, dict) else str(t) for t in next(r for r in reg if r["name"] == f"webharbor-{split}")["tasks"]]
    out = [(m[1].replace("-", "_"), int(m[2])) for n in names if (m := re.fullmatch(r"(.+)--(\d+)", n))]
    return [(s, k) for s, k in out if not any("llm_screenshot_shows(" in f.read_text("utf8", "ignore") for f in (ROOT/"tasks/tasks"/f"{s.replace('_', '-')}--{k}/tests").glob(f"verify_{k}.py"))]     # those ask a paid model


_wishes = {}
def wishes(site):
    if site not in _wishes:
        _wishes[site] = [json.loads(x) for x in (SITES/site/"tasks.jsonl").read_text("utf8").splitlines() if x.strip()]
    return _wishes[site]


def wish(site, k):
    return next(t for t in wishes(site) if re.search(rf"--{k}$", t["id"]))


# Setting up -----------------------------------------------------------------------------------------------------------
def prepare():
    LINUX.mkdir(exist_ok=True)                              # what some sites expect and Windows lacks: there is one user per copy, so nothing to lock
    (LINUX/"fcntl.py").write_text("LOCK_SH, LOCK_EX, LOCK_NB, LOCK_UN = 1, 2, 4, 8\nflock = lockf = lambda *a, **k: None\n")
    (LINUX/"pysqlite3.py").write_text("from sqlite3 import *\nfrom sqlite3 import dbapi2\n")
    BUILD.mkdir(exist_ok=True)
    (BUILD/"sitecustomize.py").write_text(LOCKS)
    def unpack(f):
        mark = SITES/f.name.split(".")[0]/".unpacked"
        if not mark.exists():
            with tarfile.open(f) as t:
                t.extractall(SITES, filter="data")
            mark.write_text("")
    with concurrent.futures.ThreadPoolExecutor(3) as p:
        list(p.map(unpack, sorted((ROOT/"packs").glob("*.tar.gz"))))
    n = 0
    for f in itertools.chain(SITES.glob("*/*.py"), SITES.glob("*/templates/**/*.html")):     # day without a zero: %-d on Linux, %#d here
        x = f.read_bytes()
        y = re.sub(rb"%-([dmIHMSjy])", rb"%#\1", x)
        if x != y:
            f.write_bytes(y)
            n += 1
    print(n, "files with Linux dates")
    text = re.sub(r"\\\r?\n", "", "\n".join(x for x in (ROOT/"repo/Dockerfile").read_text("utf8").splitlines() if not x.lstrip().startswith("#")))
    jobs = {}                                               # site -> its own steps, so that one that breaks does not stop the others
    for line in re.findall(r"^RUN (.*)$", text, re.M):
        if "/opt/WebSyn/" not in line or "pip3" in line:
            continue
        site = None
        for x in line.split("&&"):
            x = re.sub(r"^[\s(]+", "", x).rstrip()
            while x.endswith(")") and x.count(")") > x.count("("):
                x = x[:-1].rstrip()
            if re.search(r"check_\w+\.py|asset_state", x):    # their file lists compare Linux paths
                continue
            site = (re.search(r"/opt/WebSyn/([a-z0-9_]+)", x) or [0, site])[1]
            if site:
                jobs.setdefault(site, []).append(x)

    def build(site):
        steps = jobs[site]
        mark = SITES/site/(".made_%08x" % hash_of(" && ".join(steps)))
        if mark.exists() or not any("python" in x for x in steps):
            return None
        cmd = re.sub(r"\bpython3?\b", PY.replace("\\", "/"), " && ".join(steps).replace("/opt/WebSyn", SITES.as_posix()))
        r = subprocess.run([r"C:\Program Files\Git\bin\bash.exe", "-c", cmd], capture_output=True, text=True, timeout=600, creationflags=HIDE, env=dict(os.environ, PYTHONUTF8="1", PYTHONPATH=f"{BUILD};{LINUX}"), errors="replace")
        if r.returncode:
            return site, (r.stderr or r.stdout).strip()[-400:]
        mark.write_text("")
    with concurrent.futures.ThreadPoolExecutor(4) as p:
        for x in p.map(build, jobs):
            if x:
                print("build failed:", x[0], "|", x[1].replace("\n", " / "), flush=True)
    print(len(list(SITES.glob("*/.unpacked"))), "sites unpacked,", len(jobs), "with build steps, without starting data:", [d.name for d in SITES.iterdir() if d.is_dir() and not list(d.glob("instance_seed/*"))])


def hash_of(s):
    import zlib
    return zlib.crc32(s.encode())


def keep(src, to):
    """A copy of a database that may be in use."""
    to.parent.mkdir(parents=True, exist_ok=True)
    a, b = sqlite3.connect(f"file:{src.as_posix()}?mode=ro", uri=True), sqlite3.connect(to)
    try:
        a.backup(b)
        b.close()
    except sqlite3.DatabaseError:                           # only called .db
        b.close()
        shutil.copy2(src, to)
    finally:
        a.close()


class Copy:
    """One running copy of a site, with its own database."""
    def __init__(self, site):
        self.site, self.proc = site, None
        RUNS.mkdir(parents=True, exist_ok=True)
        self.dir = pathlib.Path(tempfile.mkdtemp(dir=RUNS))/site       # some checks go by the name of the folder
        self.dir.mkdir()
        src = SITES/site
        for x in src.iterdir():
            if x.name in LINKED and x.is_dir():
                _winapi.CreateJunction(str(x), str(self.dir/x.name))
            elif x.is_dir() and x.name not in ("instance", "__pycache__"):
                shutil.copytree(x, self.dir/x.name)
            elif x.is_file():
                shutil.copy2(x, self.dir/x.name)
        if (src/"instance_seed").is_dir():
            shutil.copytree(src/"instance_seed", self.dir/"instance")
        (self.dir/"instance").mkdir(exist_ok=True)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.home = f"http://localhost:{self.port}/"

    def start(self, limit=40):
        code = f"import sys; sys.path.insert(0, '.'); from app import app; app.run(host='127.0.0.1', port={self.port}, debug=False, use_reloader=False, threaded=True)"
        env = {k: v for k, v in os.environ.items() if not re.search("KEY|TOKEN|SECRET|PASS", k, re.I)}
        self.log = open(self.dir/"server.log", "wb")
        self.proc = subprocess.Popen([PY, "-c", code], cwd=self.dir, stdout=self.log, stderr=subprocess.STDOUT, creationflags=HIDE, env=dict(env, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0", PYTHONPATH=str(LINUX)))
        t = time.time()
        while time.time()-t < limit:
            if self.proc.poll() is not None:
                raise RuntimeError("site stopped: "+(self.dir/"server.log").read_text("utf8", "replace")[-300:])
            try:
                with socket.create_connection(("127.0.0.1", self.port), .3):
                    break
            except OSError:
                time.sleep(.05)
        else:
            raise RuntimeError("site did not start")
        for f in self.dbs():                                # how everything was before the first click
            keep(f, self.dir/"_initial"/f.relative_to(self.dir/"instance"))
        return self

    def dbs(self):
        return [f for f in (self.dir/"instance").rglob("*") if f.suffix in (".db", ".sqlite", ".sqlite3")] if (self.dir/"instance").is_dir() else []

    def stop(self):
        if self.proc and self.proc.poll() is None:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.proc.pid)], capture_output=True, creationflags=HIDE)
            self.proc.wait(10)
        if self.proc:
            self.log.close()

    def remove(self):
        self.stop()
        for n in LINKED:
            if os.path.isjunction(self.dir/n):
                os.rmdir(self.dir/n)                        # the link only, never what it points to
        for _ in range(4):
            shutil.rmtree(self.dir.parent, ignore_errors=True)
            if not self.dir.parent.exists():
                return
            time.sleep(.3)

    def grade(self, k, steps, answer, shots, seen, cookies=()):
        """WebHarbor's own check. steps: [(address, action, what was typed, address after, text of the page before)]; shots: one picture more than steps; seen: the last page"""
        t, out = wish(self.site, k), self.dir/"_run"
        port = int(re.search(r":(\d+)", t["web"])[1])
        there = lambda u: u.replace(f":{self.port}", f":{port}")
        (out/"screenshots").mkdir(parents=True, exist_ok=True)
        for i, png in enumerate(shots):
            (out/"screenshots"/f"step_{i:03d}.png").write_bytes(png)
        rows = [dict(step=i, url=there(a), url_before=there(a), action=what, params=dict(text=typed, value=typed) if typed else {}, thought="", observed_text=text, extracted_content=text, url_after=there(b), action_result=dict(success=True),
                     screenshot_before=f"step_{i:03d}.png", screenshot_after=f"step_{i+1:03d}.png") for i, (a, what, typed, b, text) in enumerate(steps)]
        last = rows[-1]["url_after"] if rows else t["web"]
        rows.append(dict(step=len(rows), url=last, url_before=last, action_result=dict(success=True), action="done", params=dict(text=answer, success=True), thought="", observed_text=seen, extracted_content=answer, url_after=last,
                         screenshot_before=f"step_{len(rows):03d}.png", screenshot_after=f"step_{len(rows):03d}.png"))
        (out/"trajectory.json").write_text(json.dumps(dict(task=t["ques"], task_id=t["id"], start_url=t["web"], run_kind="browser", model="local", steps=rows, terminated=True, termination_reason="agent_done", success_self_report=True,
                                                           final_answer=answer, final_url=last, final_observed_text=seen)), "utf8")
        (out/"browser-state.json").write_text(json.dumps(dict(cookies=list(cookies), origins=[])), "utf8")
        for d in ("initial_state", "after_state"):
            (out/d).mkdir(exist_ok=True)
        for f in self.dbs():
            seed = self.dir/"_initial"/f.relative_to(self.dir/"instance")
            for src, names in ((seed, ("initial.db", "initial_state.db", f"initial_state/{f.name}")), (f, ("after.db", "after_state.db", f"after_state/{f.name}"))):
                if src.is_file():
                    for n in names:
                        keep(src, out/n)
        test = ROOT/"tasks/tasks"/f"{self.site.replace('_', '-')}--{k}"/"tests"
        shutil.copytree(test, self.dir/"verify", dirs_exist_ok=True)
        name = re.search(r'WH_VERIFY_MODULE = "([^"]+)"', (test.parent/"task.toml").read_text("utf8"))[1]
        r = subprocess.run([PY, str(pathlib.Path(__file__).with_name("wh_grade.py")), str(self.dir), name, "--run_dir", str(out)], cwd=self.dir/"verify", capture_output=True, timeout=90, creationflags=HIDE,
                           env=dict(os.environ, PYTHONUTF8="1", WH_SITE=self.site, WH_PORT=str(port), WH_TASK_ID=t["id"], WH_TASK_QUES=t["ques"], WH_START_URL=t["web"], WH_VERIFY_MODULE=name, WH_CONTAINER="here"))
        said = r.stdout.decode("utf8", "replace")
        for i in [m.start() for m in re.finditer(r"\{", said)]:
            try:
                v = json.JSONDecoder().raw_decode(said[i:])[0]
            except ValueError:
                continue
            for key in ("pass", "passed", "verdict", "success", "reward"):
                if key in v:
                    good = v[key] if isinstance(v[key], bool) else str(v[key]).lower() in ("pass", "true", "1", "1.0", "success")
                    return good, str(v.get("reason") or v)[:400]
        return False, "check broke: "+(r.stderr.decode("utf8", "replace").strip()[-300:] or said[-200:])


def check(names):
    def one(s):
        c = None
        try:
            t = time.time()
            c = Copy(s)
            c.start()
            with urllib.request.urlopen(c.home, timeout=20) as r:
                n = len(r.read())
            return s, n > 500, f"{time.time()-t:.1f} s, {n} letters, {len(c.dbs())} database"
        except Exception as e:
            return s, False, str(e).replace("\n", " / ")[-260:]
        finally:
            if c:
                c.remove()
    with concurrent.futures.ThreadPoolExecutor(6) as p:
        rows = []
        for f in concurrent.futures.as_completed([p.submit(one, s) for s in names]):
            rows.append(f.result())
            if not rows[-1][1]:
                print("NOT", rows[-1][0], "|", rows[-1][2], flush=True)
    good = [s for s, ok, _ in rows if ok]
    (ROOT/"good.json").write_text(json.dumps(good))
    print(len(good), "of", len(rows), "sites work")


if __name__ == "__main__":
    prepare() if sys.argv[1] == "prepare" else check(sys.argv[2:] or order())
