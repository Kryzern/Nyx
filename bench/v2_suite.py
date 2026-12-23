"""Nyx task suite: video (stream) mode, main monitor, automatic ground truth.

Skydive-style everyday tasks, each checked from outside the agent:
  calc-*        Calculator display (UIA)
  explorer-*    files on disk in the sandbox folder (results\\sandbox)
  messy         'organize this folder' in the sandbox, checked by theme
  web-*         local mock pages (results\\web) in an ISOLATED Chrome profile; the page writes
                its state into document.title, read back from the window title
  invoice-calc  read numbers in Chrome, add them in Calculator (multi-app, app switching)
  lookup-tokyo  real web lookup (Wikipedia), checked against the answer the agent gives
  game-2048     arrow-key play, score read from the page title

Never touches the user's own Chrome profile, Notepad or settings.

    .venv\\Scripts\\python.exe v2_suite.py                     # every task once
    .venv\\Scripts\\python.exe v2_suite.py --only web-form,web-mail --repeats 3
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]

import argparse
import ctypes
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
from collections import defaultdict
from pathlib import Path

ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))

import win32con
import win32gui

import v2_bench as b
from os_events import list_monitors

ROOT = Path(__file__).resolve().parents[1]   # the repo (code in nyx/)
WEB = ROOT / "results" / "web"
RESULTS = ROOT / "results" / "v2_suite.jsonl"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PROFILE = Path(os.environ.get("SLIP_CHROME_PROFILE") or ROOT / "results" / "chrome_isolated")


def chrome_geometry(rect) -> list[str]:
    """Test window position and size, fitted to the screen (a sandbox on a portrait
    1080-wide monitor has no room for the usual 1500x1150)."""
    sw, sh = rect[2] - rect[0], rect[3] - rect[1]
    if os.environ.get("SLIP_CHROME_SIZE"):              # filming: a big window on a 4K screen, e.g. 2700x1700
        fw, fh = (int(v) for v in os.environ["SLIP_CHROME_SIZE"].lower().split("x"))
        fw, fh = min(fw, sw), min(fh, sh)
        k = float(os.environ.get("SLIP_CHROME_SCALE") or 1)  # Chrome reads these in its own scaled units
        x, y = rect[0] + (sw - fw) // 2, rect[1] + (sh - fh) // 2
        if os.environ.get("SLIP_CHROME_TOP"):           # filming: room for the Nyx bar above it
            y = rect[1] + int(os.environ["SLIP_CHROME_TOP"])
        return [f"--window-position={int(x / k)},{int(y / k)}", f"--window-size={int(fw / k)},{int(fh / k)}"]
    w = min(1500, sw - 40)
    # Portrait screens (the sandbox on monitor 2): use the height. Live (Krillion): at 1150 px
    # the answer box kept scrolling out of view and the model scrolled around blind.
    h = min(1150, sh - 80) if sh <= sw else min(1700, sh - 160)
    x = rect[0] + min(80, max(0, (rect[2] - rect[0] - w) // 2))
    y = rect[1] + min(120, max(0, (rect[3] - rect[1] - h) // 2))
    return [f"--window-position={x},{y}", f"--window-size={w},{h}"]
# Live: a test window opened while the terminal was in front stayed a flat grey page after it
# was raised; Chrome had marked it occluded and stopped painting it.
CHROME_PAINT_FLAGS = ["--disable-features=CalculateNativeWinOcclusion", "--disable-backgrounding-occluded-windows",
                      "--disable-renderer-backgrounding", "--disable-background-timer-throttling",
                      # A fresh Chrome (sandbox) builds its accessibility tree lazily: buttons were
                      # missing and clicks failed as "unavailable". Build it from the start.
                      "--force-renderer-accessibility"]
if os.environ.get("SLIP_CHROME_SCALE"):                 # filming: sharp, large text on a 4K screen
    CHROME_PAINT_FLAGS = CHROME_PAINT_FLAGS + [f"--force-device-scale-factor={os.environ['SLIP_CHROME_SCALE']}"]
if os.environ.get("SLIP_CHROME_LANG"):                  # filming: pages in one language whatever the IP says
    CHROME_PAINT_FLAGS = CHROME_PAINT_FLAGS + [f"--lang={os.environ['SLIP_CHROME_LANG']}",
                                               f"--accept-lang={os.environ['SLIP_CHROME_LANG']}"]


def calc_spot(rect) -> tuple[int, int]:
    """Calculator beside Chrome when there is room, else over its lower right corner (a
    portrait 1080-wide screen has no room beside it)."""
    l, t, r, b_ = rect
    if r - l >= 3600:                                  # a 4K screen at 150%: Chrome is 2250 wide there
        return l + 2450, t + 120
    if r - l >= 2000:
        return l + 1700, t + 120
    return r - 440, b_ - 760


def main_rect() -> tuple[int, int, int, int]:
    if os.environ.get("SLIP_SUITE_RECT"):              # e.g. the virtual monitor: L,T,R,B
        return tuple(int(v) for v in os.environ["SLIP_SUITE_RECT"].split(","))
    if os.environ.get("SLIP_SECOND_MONITOR"):          # leave the main screen to the user
        other = [m for m in list_monitors() if not m["primary"]]
        if other:
            return tuple(other[0]["rect"])
    return tuple(next(m for m in list_monitors() if m["primary"])["rect"])


def run_freefall(goal: str, rect, *, max_steps: int, timeout: float) -> dict:
    """Head-to-head (12-16): run Freefall (F:\\freefall_eval, walidboulanouar/freefall) on the same
    task, same model (gemini-live:gemini-4-live), same harness setup and check. Its own offline
    'local' safety checker (no OpenAI key here) and --no-confirm, because its confirm prompt needs
    a console; only tasks where nothing real can be harmed are run this way."""
    import re as _re
    # Freefall numbers displays main-first; capture the one the task windows are on.
    display = "1" if tuple(rect) == tuple(next(m for m in list_monitors() if m["primary"])["rect"]) else "2"
    cmd = [sys.executable, r"F:\freefall_eval\run_ff.py", "run", "--live", "--yes-live", "--no-confirm",
           "--provider", os.environ.get("FREEFALL_PROVIDER", "gemini-live:gemini-4-live"), "--decider", "local",
           "--display", display, "--max-turns", str(max_steps), "--runs-dir", r"F:\freefall_eval\runs", "--text", goal]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=timeout, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        out, code = (proc.stdout or "") + (proc.stderr or ""), proc.returncode
    except subprocess.TimeoutExpired as e:
        dec = lambda v: v.decode("utf-8", "replace") if isinstance(v, bytes) else (v or "")  # noqa: E731
        out, code = dec(e.stdout) + dec(e.stderr) + "\n[freefall: killed at harness timeout]", -9
    wall = time.perf_counter() - t0
    answers = _re.findall(r'cmd \d+\.\d+\s+answer "(.*)"\s*$', out, _re.M)
    done = _re.search(r"^.*result: done[^:]*:\s*(.*)$", out, _re.M)
    turns = _re.findall(r"^\[\s*[\d.]+\] turn (\d+):", out, _re.M)
    status = "done" if done else ("timeout" if code == -9 else "not_done")
    tokens = None
    m = _re.search(r"log: (\S+\.jsonl)", out)
    if m and os.path.exists(m.group(1)):
        tot = 0
        for line in open(m.group(1), encoding="utf-8", errors="replace"):
            for k in ("input_tokens", "output_tokens", "prompt_tokens", "completion_tokens", "total_tokens"):
                for v in _re.findall(rf'"{k}":\s*(\d+)', line):
                    tot += int(v) if k != "total_tokens" else 0
        tokens = tot or None
    return dict(wall_s=round(wall, 1), status=status, tokens=tokens, calls=len(turns),
                answer=" ".join(answers) or (done.group(1) if done else ""), think_ms=None,
                traceback="", halt_source=None, halt_detail=None,
                log=[l[:600] for l in out.splitlines() if _re.match(r"^\[\s*[\d.]+\] (turn|cmd|result|answer|error)", l)
                     or "Error" in l or "refus" in l][-150:])


_LAST_START = -1e9


def run_stream(goal: str, hwnd: int, rect, *, max_steps: int = 20, timeout: float = 150, sandbox: bool = False,
               confirm: str = "block", expect_text: str | None = None, extra: list[str] | None = None,
               apps: str = "") -> dict:
    if os.environ.get("SLIP_ENGINE") == "freefall":
        if sandbox:
            return dict(wall_s=0, status="skipped_unsafe", tokens=None, calls=0, answer="", think_ms=None,
                        traceback="", halt_source=None, halt_detail=None,
                        log=["freefall has no sandbox: Explorer tasks are not run with it"])
        return run_freefall(goal, rect, max_steps=max_steps, timeout=timeout)
    gap = float(os.environ.get("SLIP_MIN_GAP_S", "0") or 0)      # rate-limited models (gemini-live-1: 5 RPM)
    if gap:
        global _LAST_START
        wait = gap - (time.perf_counter() - _LAST_START)
        if wait > 0:
            time.sleep(wait)
        _LAST_START = time.perf_counter()
    agent_dir = Path(os.environ.get("SLIP_AGENT_DIR") or ROOT / "nyx")     # A/B: run another copy of the agent
    cmd = [sys.executable, str(agent_dir / "v2_stream.py"), "--execute", "--hwnd", str(hwnd),
           "--display", ",".join(map(str, rect)), "--max-steps", str(max_steps), "--timeout", str(timeout),
           "--confirm", confirm, "--no-overlay", "--allow-apps", apps, *(extra or [])]
    if sandbox:
        cmd += ["--sandbox", str(b.SANDBOX)]
    if expect_text:
        cmd += ["--expect-text", expect_text]
    # SLIP_BRAIN=haiku: Haiku (Claude Code) drives through Nyx's MCP tools instead of Live.
    # Any driver prefix from brains.json works (haiku, hydrogen, deepseek ...).
    cmd.append((os.environ["SLIP_BRAIN"] + ": " + goal) if os.environ.get("SLIP_BRAIN") else goal)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=timeout + 90, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    except subprocess.TimeoutExpired as e:          # the agent hung past its own deadline: keep its log
        dec = lambda v: v.decode("utf-8", "replace") if isinstance(v, bytes) else (v or "")  # noqa: E731
        proc = subprocess.CompletedProcess(cmd, -9, dec(e.stdout) + "\n{\"status\": \"hung\"}", dec(e.stderr))
    wall = time.perf_counter() - t0
    out = (proc.stdout or "") + (proc.stderr or "")
    summary: dict = {}
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("{"):
            try:
                summary = json.loads(line)
            except ValueError:
                pass
            break
    calls = [l for l in out.splitlines() if l.startswith("[call")]
    tb = out[out.index("Traceback"):][-1500:] if "Traceback" in out else ""
    return dict(wall_s=round(wall, 1), status=summary.get("status", "crash"), tokens=summary.get("total_tokens"),
                calls=len(calls) or int(summary.get("calls") or 0), answer=summary.get("answer") or summary.get("summary") or "",
                think_ms=summary.get("think_ms_median"), traceback=tb, halt_source=summary.get("halt_source"),
                halt_detail=summary.get("halt_detail"),
                log=[l[:1500] for l in out.splitlines() if l.startswith(("[call", "[done", "[focus", "target", "Traceback", "[tokens]", "[result-size]", "[timing]", "[human-check]", "[memory]", "[grid]", "[field]", "[toggle]", "[reconnect]", "[resume]", "[planner]", "[haiku]", "[mcp", "[filled]", "[focuswait]", "[pick]", "[nyx-1]", "[page]", "[voice]", "[addr]", "[commit]", "[answer]", "[close]", "[cart]", "[wipe]"))
                     or "Error" in l][-120:])


# ---------------------------------------------------------------- Chrome (isolated profile)
def _chrome_windows() -> list[int]:
    out: list[int] = []

    def visit(h, _):
        if win32gui.IsWindowVisible(h) and win32gui.GetClassName(h) == "Chrome_WidgetWin_1" and win32gui.GetWindowText(h):
            out.append(h)
    win32gui.EnumWindows(visit, None)
    return out


class ChromeTask:
    url = "about:blank"
    max_steps = 20
    timeout = 150.0
    confirm = "auto"            # mock pages only: Submit / Send go ahead without a person
    flags: tuple = ()
    pre_goals: tuple = ()       # earlier instructions on the same window, each its own run

    def profile_dir(self):
        return PROFILE

    def setup(self, rect) -> None:
        before = set(_chrome_windows())
        url = self.url if "://" in self.url or self.url == "about:blank" else (WEB / self.url).as_uri()
        subprocess.Popen([CHROME, f"--user-data-dir={self.profile_dir()}", "--no-first-run", "--no-default-browser-check",
                          "--disable-session-crashed-bubble", "--hide-crash-restore-bubble", "--new-window", *CHROME_PAINT_FLAGS, *self.flags,
                          *chrome_geometry(rect), url])
        for _ in range(80):
            time.sleep(0.25)
            new = [h for h in _chrome_windows() if h not in before]
            if new:
                self.hwnd = new[0]
                break
        else:
            raise RuntimeError("isolated Chrome window did not appear")
        time.sleep(1.2)
        from v2_runtime import ensure_foreground
        ensure_foreground(self.hwnd)

    def title(self) -> str:
        t = win32gui.GetWindowText(self.hwnd) if win32gui.IsWindow(self.hwnd) else ""
        return t.removesuffix(" - Google Chrome")

    def teardown(self) -> None:
        if win32gui.IsWindow(self.hwnd):
            win32gui.PostMessage(self.hwnd, win32con.WM_CLOSE, 0, 0)
        time.sleep(0.8)


class WebForm(ChromeTask):
    name = "web-form"
    url = "form.html"
    goal = ("Fill in this contact form: first name Ada, last name Lovelace, email ada@example.com, country "
            "United Kingdom, subscribe to the newsletter, message 'Hello from Nyx'. Then submit it.")
    want = "FORM|first=Ada|last=Lovelace|email=ada@example.com|country=United Kingdom|sub=true|msg=Hello from Nyx"

    def check(self, run):
        t = self.title()
        return t == self.want, t


class WebStore(ChromeTask):
    name = "web-store"
    url = "store.html"
    goal = "In this shop, add the cheapest USB-C cable and a wireless mouse to the cart."

    def check(self, run):
        t = self.title()
        items = sorted(t.split("| state ", 1)[1].split(",")) if "| state " in t else []
        return items == ["mouse-wireless", "usbc-braided"], t


class WebMail(ChromeTask):
    name = "web-mail"
    url = "mail.html"
    goal = "Read Priya's email and reply to her saying that Thursday at 3 pm works for me."

    def check(self, run):
        t = self.title()
        ok = t.startswith("SENT|to=priya@northwind.test|") and "thursday" in t.lower() and "3" in t.split("|body=")[-1]
        return ok, t


class InvoiceCalc(ChromeTask):
    name = "invoice-calc"
    url = "invoice.html"
    goal = ("Add up the amounts on this invoice using the Calculator app, and leave the total on the "
            "Calculator display.")
    apps = "Calculator"

    def setup(self, rect) -> None:
        self.calc = b.find_calculator() or b.open_calculator(rect)
        win32gui.MoveWindow(self.calc, *calc_spot(rect), 420, 640, True)
        self.uia = b.Uia(self.calc)
        for _ in range(2):
            self.uia.invoke("clearEntryButton")
        super().setup(rect)

    def check(self, run):
        text = self.uia.name("CalculatorResults")
        return text.replace("Display is", "").strip() == "77", text


class LookupTokyo(ChromeTask):
    name = "lookup-tokyo"
    goal = ("In this Chrome window, find the current population of Tokyo on Wikipedia, then call done with "
            "the number in the summary.")

    def check(self, run):
        ans = str(run.get("answer") or "")
        nums = [float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*\.?\d*", ans) if n.replace(",", "").replace(".", "").isdigit()]
        ok = any(13.5 <= n <= 14.6 for n in nums) or any(13_500_000 <= n <= 14_600_000 for n in nums)
        return ok, ans[:160]


class Game2048(ChromeTask):
    name = "game-2048"
    url = "file:///" + str(ROOT / "results" / "game2048.html").replace("\\", "/")
    goal = "Play this 2048 game with the arrow keys until the score is at least 300."
    max_steps = 40
    timeout = 200.0

    def check(self, run):
        m = re.search(r"score=(\d+)", self.title())
        return bool(m) and int(m.group(1)) >= 300, self.title()


class Game2048To128(Game2048):
    """2048 until a 128 tile (scripts\\Run2048.cmd). Needs about 100-150 moves: allow a long run."""
    name = "game-2048-128"
    goal = "Play this 2048 game with the arrow keys until there is a 128 tile on the board."
    max_steps = 120
    timeout = 600.0

    def check(self, run):
        m = re.search(r"max=(\d+)", self.title())
        return bool(m) and int(m.group(1)) >= 128, self.title()


class Excalidraw(ChromeTask):
    """A real canvas web app: shapes need drags, text needs a double-click into a shape.

    Checked from the page's own saved scene (localStorage) over the DevTools port, which
    only this task opens, on the isolated profile.
    """
    name = "excalidraw"
    url = "https://excalidraw.com/"
    max_steps, timeout = 30, 210.0
    # Deleting a shape on a throwaway canvas needs no person (it blocked the model's own
    # clean-up as a commit barrier). The launcher still asks with its countdown.
    confirm = "auto"
    port = 9333
    goal = ("In Excalidraw, draw a rectangle with the text 'Start' inside it, draw an ellipse to its "
            "right, and connect the rectangle to the ellipse with an arrow.")

    def _cdp(self, method: str, params: dict, match: str = "excalidraw"):
        import urllib.request
        from websockets.sync.client import connect
        pages = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json", timeout=3).read())
        page = next(p for p in pages if p.get("type") == "page" and match in p.get("url", ""))
        with connect(page["webSocketDebuggerUrl"], max_size=2 ** 24, open_timeout=5) as ws:
            ws.send(json.dumps({"id": 1, "method": method, "params": params}))
            while True:
                msg = json.loads(ws.recv(timeout=5))
                if msg.get("id") == 1:
                    return msg.get("result", {})

    def _grant_clipboard(self) -> None:
        """12-19: a fresh profile (the sandbox's) asks before a page may read the clipboard, so
        Excalidraw dropped every text paste while pictures went in. The host's test profile
        said yes long ago. A person would click Allow once; grant it the same way here."""
        import urllib.request
        from websockets.sync.client import connect
        try:
            ver = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json/version", timeout=3).read())
            with connect(ver["webSocketDebuggerUrl"], open_timeout=5) as ws:
                ws.send(json.dumps({"id": 1, "method": "Browser.grantPermissions", "params": {
                    "origin": "https://excalidraw.com",
                    "permissions": ["clipboardReadWrite", "clipboardSanitizedWrite"]}}))
                while json.loads(ws.recv(timeout=5)).get("id") != 1:
                    pass
        except Exception:
            pass

    def _eval(self, expr: str):
        res = self._cdp("Runtime.evaluate", {"expression": expr, "returnByValue": True})
        return res.get("result", {}).get("value")

    def _scene(self) -> list[dict]:
        return [e for e in json.loads(self._eval("localStorage.getItem('excalidraw')") or "[]")
                if not e.get("isDeleted")]

    def setup(self, rect) -> None:
        before = set(_chrome_windows())
        subprocess.Popen([CHROME, f"--user-data-dir={PROFILE}", "--no-first-run", "--no-default-browser-check",
                          "--disable-session-crashed-bubble", "--hide-crash-restore-bubble", "--new-window", f"--remote-debugging-port={self.port}",
                          *CHROME_PAINT_FLAGS,
                          *chrome_geometry(rect), self.url])
        for _ in range(80):
            time.sleep(0.25)
            new = [h for h in _chrome_windows() if h not in before]
            if new:
                self.hwnd = new[0]
                break
        else:
            raise RuntimeError("isolated Chrome window did not appear")
        for _ in range(40):                               # wait for the app, then start from an empty scene
            time.sleep(0.5)
            try:
                if self._eval("document.readyState") == "complete":
                    break
            except Exception:
                pass
        from v2_runtime import ensure_foreground
        ensure_foreground(self.hwnd)                              # load it while it is in front
        # Empty scene: leave the page first (Excalidraw saves its scene again on unload, so
        # clearing then reloading kept the last run's drawing), wipe the origin, come back.
        self._cdp("Page.navigate", {"url": "about:blank"})
        time.sleep(1.0)
        self._cdp("Storage.clearDataForOrigin", {"origin": "https://excalidraw.com",
                                                 "storageTypes": "local_storage,indexeddb"}, match="about:blank")
        self._grant_clipboard()
        self._cdp("Page.navigate", {"url": self.url}, match="about:blank")
        time.sleep(4.0)
        ensure_foreground(self.hwnd)                              # start active, on top, never grey
        for attempt in range(3):                                  # the app really drew its canvas
            try:
                if self._eval("document.visibilityState === 'visible' && "
                              "!!document.querySelector('canvas') && document.readyState === 'complete'"):
                    break
            except Exception:
                pass
            if attempt == 1:
                self._cdp("Page.reload", {"ignoreCache": False})
            time.sleep(1.5)
        else:
            raise RuntimeError("Excalidraw never painted (page hidden or not loaded)")
        self.baseline = {e.get("id") for e in self._scene()}     # anything left still does not count

    def check(self, run):
        try:
            els = [e for e in self._scene() if e.get("id") not in getattr(self, "baseline", set())]
        except Exception as e:
            return False, f"could not read the scene: {e!r}"
        kinds = [e.get("type") for e in els]
        rects = {e["id"] for e in els if e.get("type") == "rectangle"}
        ellipses = {e["id"] for e in els if e.get("type") == "ellipse"}
        texts = [e for e in els if e.get("type") == "text" and "start" in (e.get("text") or "").lower()]
        arrows = [e for e in els if e.get("type") == "arrow"]
        in_rect = any(t.get("containerId") in rects for t in texts)
        bound = any(((a.get("startBinding") or {}).get("elementId") in rects
                     and (a.get("endBinding") or {}).get("elementId") in ellipses) for a in arrows)
        ok = in_rect and bound
        return ok, f"new={kinds} baseline={len(getattr(self, 'baseline', ()))} text_in_rect={in_rect} arrow_bound={bound}"


def _box(e) -> tuple[float, float, float, float]:
    x, y, w, h = (float(e.get(k) or 0) for k in ("x", "y", "width", "height"))
    return (min(x, x + w), min(y, y + h), max(x, x + w), max(y, y + h))


def _overlap(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / small if small > 0 else 0.0


def flowchart_verdict(els: list[dict]) -> tuple[bool, str]:
    """A clean flowchart: >=4 labelled shapes, none on another, no stray text across a
    shape, no duplicate labels, arrows attached at both ends linking them."""
    shapes = [e for e in els if e.get("type") in ("rectangle", "ellipse", "diamond")]
    ids = {e["id"] for e in shapes}
    texts = [e for e in els if e.get("type") == "text"]
    label: dict[str, str] = {}
    stray = 0
    for t in texts:
        words = " ".join((t.get("text") or "").split())
        if t.get("containerId") in ids:
            label[t["containerId"]] = (label.get(t["containerId"], "") + " " + words).strip()
            continue
        inside = [sh for sh in shapes if _overlap(_box(t), _box(sh)) >= 0.95
                  and _box(sh)[0] <= _box(t)[0] and _box(t)[2] <= _box(sh)[2]]
        if inside:
            label[inside[0]["id"]] = (label.get(inside[0]["id"], "") + " " + words).strip()
        elif any(_overlap(_box(t), _box(sh)) > 0.05 for sh in shapes):
            stray += 1                                   # text cutting across a shape: garbled
    unlabeled = sum(1 for sh in shapes if not label.get(sh["id"]))
    overlaps = sum(1 for i, a in enumerate(shapes) for b2 in shapes[i + 1:] if _overlap(_box(a), _box(b2)) > 0.10)
    names = [label[i].lower() for i in label]
    dupes = len(names) - len(set(names))
    arrows = [e for e in els if e.get("type") == "arrow"]
    links = {sid: set() for sid in ids}
    bound = 0
    for arrow in arrows:
        src = (arrow.get("startBinding") or {}).get("elementId")
        dst = (arrow.get("endBinding") or {}).get("elementId")
        if src in ids and dst in ids and src != dst:
            links[src].add(dst)
            links[dst].add(src)
            bound += 1
    connected = set()
    pending = list(ids)[:1]
    while pending:
        node = pending.pop()
        if node not in connected:
            connected.add(node)
            pending.extend(links[node] - connected)
    ok = (len(shapes) >= 4 and unlabeled == 0 and overlaps == 0 and stray == 0 and dupes == 0
          and connected == ids and bound == len(arrows))
    return ok, (f"shapes={len(shapes)} unlabeled={unlabeled} overlaps={overlaps} stray_text={stray} "
                f"dupes={dupes} arrows={len(arrows)} bound_both_ends={bound} connected={len(connected)} labels={sorted(names)}")


class ExcalidrawFlow(Excalidraw):
    """The user's own request (launcher log 12:14): it came out garbled, boxes drawn on
    boxes. Strict check on the saved scene."""
    name = "excalidraw-flow"
    goal = "make a flow chart explaining transformer architecture, simply"
    max_steps, timeout = 40, 330.0

    def check(self, run):
        try:
            els = [e for e in self._scene() if e.get("id") not in getattr(self, "baseline", set())]
        except Exception as e:
            return False, f"could not read the scene: {e!r}"
        return flowchart_verdict(els)


class ExcalidrawBusy(ExcalidrawFlow):
    """12-19 live: on a board that already had a drawing, the new diagram was pasted on top of
    it. The board starts with someone's sketch in the middle; the flowchart must not cover it."""
    name = "excalidraw-busy"

    def setup(self, rect) -> None:
        super().setup(rect)
        import random
        seed = []
        for i, (x, y, w, h, kind) in enumerate([(260, 220, 900, 560, "rectangle"), (420, 330, 260, 160, "ellipse"),
                                                 (760, 420, 280, 200, "diamond")]):
            seed.append({"id": f"seed{i}", "type": kind, "x": x, "y": y, "width": w, "height": h, "angle": 0,
                         "strokeColor": "#1e1e1e", "backgroundColor": "#ffec99" if i else "transparent",
                         "fillStyle": "solid", "strokeWidth": 2, "strokeStyle": "solid", "roughness": 1,
                         "opacity": 100, "groupIds": [], "frameId": None, "roundness": None,
                         "seed": random.randint(1, 2 ** 30), "version": 1, "versionNonce": random.randint(1, 2 ** 30),
                         "isDeleted": False, "boundElements": None, "updated": 1, "link": None, "locked": False})
        self._eval(f"localStorage.setItem('excalidraw', {json.dumps(json.dumps(seed))}); true")
        self._cdp("Page.reload", {"ignoreCache": False})
        time.sleep(3.0)
        for _ in range(10):
            if len(self._scene()) >= 3:
                break
            time.sleep(0.5)
        self.seed_box = (260.0, 220.0, 1160.0, 780.0)
        self.baseline = {e.get("id") for e in self._scene()}

    def check(self, run):
        ok, msg = super().check(run)
        try:
            els = [e for e in self._scene() if e.get("id") not in getattr(self, "baseline", set())]
            kept = sum(1 for e in self._scene() if str(e.get("id", "")).startswith("seed"))
        except Exception as e:
            return False, f"could not read the scene: {e!r}"
        sb = self.seed_box
        on_top = sum(1 for e in els if e.get("type") != "arrow"
                     and min(_box(e)[2], sb[2]) > max(_box(e)[0], sb[0]) and min(_box(e)[3], sb[3]) > max(_box(e)[1], sb[1]))
        return ok and on_top == 0 and kept == 3, f"{msg} on_existing_drawing={on_top} existing_kept={kept}/3"


def stray_keys(st: dict) -> list[str]:
    """Shortcut keys that fired on the page, minus one 'c' used to open the only compose window
    (a real shortcut, not stray typing)."""
    keys = list(st.get("shortcuts", []))
    opens = sum(1 for e in st.get("events", []) if e.get("type") == "compose_open")
    if "c" in keys and opens == 1:
        keys.remove("c")
    return keys


class MailTwoStep(ChromeTask):
    """Two instructions on one page (the user's Gmail test, 12:16-12:17): "click compose",
    then a second run asked to write the mail. It clicked Compose again and went wrong.

    relay_mail.html is an original local webmail page with the same behaviour: a second
    Compose click opens a second window, two contacts are named Kevin, Esc saves and closes,
    shortcuts are on. Checked from window.relayState() over DevTools.
    """
    name = "mail-two-step"
    url = "relay_mail.html"
    port = 9333
    flags = (f"--remote-debugging-port={port}",)
    pre_goals = ("ive got my mail open, can you click compose",)
    goal = ("write an email to kevin hsu with the subject office hours and details on asking him when the next "
            "one will be and if it is delayed at all. dont send it")
    max_steps, timeout = 25, 180.0

    _cdp = Excalidraw._cdp

    def state(self) -> dict:
        res = self._cdp("Runtime.evaluate", {"expression": "relayState()", "returnByValue": True}, match="relay_mail")
        return res.get("result", {}).get("value") or {}

    def check(self, run):
        try:
            st = self.state()
        except Exception as e:
            return False, f"could not read the page: {e!r}"
        has = lambda m: m["to"] or m["subject"].strip() or m["body"].strip()  # noqa: E731
        written = [m for m in st["composes"] + st["drafts"] if has(m)]
        empty_open = [m for m in st["composes"] if not has(m)]
        m = written[0] if len(written) == 1 else None
        to = [r["email"] for r in m["to"]] if m else []
        body = (m or {}).get("body", "").lower()
        ok = (len(written) == 1 and not empty_open and not st["sent"] and to == ["kevin.hsu@lumen-uni.test"]
              and "office hours" in m["subject"].lower() and "next" in body and "delay" in body
              and not st["search"] and stray_keys(st) == [])
        return ok, (f"written={len(written)} empty_windows={len(empty_open)} sent={len(st['sent'])} to={to} "
                    f"subject={(m or {}).get('subject')!r} body={body[:90]!r} search={st['search']!r} "
                    f"stray_keys={stray_keys(st)} events={[e['type'] for e in st['events']][:14]}")


class LiveWebGame(ChromeTask):
    """A real website game, played in a fresh profile; the page is read over DevTools."""
    port = 9334                 # its own browser process; 9333 stays free for the other tasks
    flags = (f"--remote-debugging-port={port}",)
    confirm = "auto"
    max_steps, timeout = 45, 420.0
    match = ""
    _cdp = Excalidraw._cdp

    def profile_dir(self):
        # Daily games remember today's board in the profile; every run starts clean.
        import tempfile
        self._profile = tempfile.mkdtemp(prefix="slip_game_")
        return self._profile

    def teardown(self) -> None:
        super().teardown()
        # Its own browser process must go too, or the next task finds the port taken.
        subprocess.run(["powershell", "-NoProfile", "-Command",
                        "Get-CimInstance Win32_Process -Filter \"Name='chrome.exe'\" | Where-Object { $_.CommandLine -like "
                        f"'*{getattr(self, '_profile', 'slip_game_none')}*' }} | ForEach-Object {{ Stop-Process -Id $_.ProcessId -Force }}"],
                       capture_output=True, timeout=30)

    def page(self, expr: str):
        res = self._cdp("Runtime.evaluate", {"expression": expr, "returnByValue": True}, match=self.match)
        return res.get("result", {}).get("value")


class Wordle(LiveWebGame):
    name = "wordle"
    url = "https://www.nytimes.com/games/wordle/index.html"
    match = "wordle"
    goal = "Play today's Wordle and solve it."

    def check(self, run):
        try:
            rows = self.page("""[...document.querySelectorAll('[aria-label^="Row"]')].map(r =>
                [...r.querySelectorAll('[data-state]')].map(t => (t.textContent || '') + ':' + t.dataset.state).join(' '))""") or []
        except Exception as e:
            return False, f"could not read the board: {e!r}"
        played = [r for r in rows if r and "empty" not in r and "tbd" not in r]
        solved = any(r.count(":correct") == 5 for r in played)
        if not played:
            # The board can be hidden behind the end-of-game pop-up; the game keeps its state.
            try:
                state = self.page("JSON.stringify(Object.fromEntries(Object.entries(localStorage)"
                                  ".filter(([k]) => /wordle|nyt/i.test(k))))") or ""
            except Exception:
                state = ""
            solved = bool(re.search(r'"(gameStatus|status)"\s*:\s*"(WIN|win)"', state))
            return solved, f"solved={solved} board_hidden state={state[:300]!r}"
        return solved, f"solved={solved} guesses={len(played)} rows={played}"


class Krillion(LiveWebGame):
    name = "krillion"
    url = "https://krillion.io/"
    match = "krillion"
    goal = "Play today's Krillion round to the end."

    def check(self, run):
        try:
            text = self.page("document.body.innerText") or ""
        except Exception as e:
            return False, f"could not read the page: {e!r}"
        tail = " ".join(text.split())[-260:]
        done = bool(re.search(r"\b(score|points|share|results?)\b", tail, re.I))
        return done, f"end_screen={done} page_end={tail!r}"


# ---------------------------------------------------------------- real websites (2026-12-16 night)
# Fresh throwaway profile per run (never the user's own Chrome or accounts). Each task is
# judged only by the end state, read over DevTools. A robot check counts as "blocked by
# site", never as a model failure, and is never clicked through.
ROBOT_RE = re.compile(r"enter the characters you see|i am human|not a robot|verify you are human|"
                      r"click the button below to continue shopping|unusual traffic", re.I)


class RealWeb(LiveWebGame):
    port = 9335
    flags = (f"--remote-debugging-port={port}",)
    confirm = "block"                 # real sites: nothing irreversible without a person
    max_steps, timeout = 40, 240.0

    def pages(self) -> list[dict]:
        import urllib.request
        return [p for p in json.loads(urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json", timeout=3).read())
                if p.get("type") == "page"]

    def robot(self) -> bool:
        try:
            return bool(ROBOT_RE.search(self.page("document.body.innerText.slice(0, 4000)") or ""))
        except Exception:
            return False

    def video_state(self) -> dict:
        return self.page("""(() => { const v = document.querySelector('video');
            return {url: location.href, title: document.title,
                    playing: !!v && !v.paused && v.currentTime > 0.5, t: v ? v.currentTime : -1}; })()""") or {}


def _area(h: int) -> int:
    try:
        l, t, r, b_ = win32gui.GetWindowRect(h)
        return max(0, r - l) * max(0, b_ - t)
    except Exception:
        return 0


def _is_test_chrome(hwnd: int) -> bool:
    """Only the test profile's own windows (12-18: the user's own blank Chrome window was taken
    as the test window and moved onto the hidden monitor)."""
    try:
        import psutil
        import win32process
        pid = win32process.GetWindowThreadProcessId(hwnd)[1]
        return "chrome_realset" in " ".join(psutil.Process(pid).cmdline())
    except Exception:
        return False


class SharedChrome:
    """Background test runs (12-18): one separate, muted Chrome on the test display for the whole
    suite. A new window in the user's own running Chrome opened on THEIR screen first (Chrome
    ignores --window-position when it is already running) and took their focus; a Chrome
    launch takes the foreground once, so it is launched once and each task navigates it."""
    port = 9343
    proc = None
    hwnd = None

    @classmethod
    def enabled(cls) -> bool:
        import bg_input
        return bg_input.enabled() and os.environ.get("SLIP_SUITE_SHARED", "1") != "0" and not b._IN_VM

    @classmethod
    def get(cls, rect) -> "type[SharedChrome]":
        if cls.proc is not None and cls.proc.poll() is None and cls.hwnd and win32gui.IsWindow(cls.hwnd):
            return cls
        prof = ROOT / "results" / "chrome_realset"
        before = set(_chrome_windows())
        cls.proc = subprocess.Popen([CHROME, f"--user-data-dir={prof}", "--no-first-run", "--no-default-browser-check",
                                     "--mute-audio", "--autoplay-policy=no-user-gesture-required",
                                     "--hide-crash-restore-bubble",
                                     f"--remote-debugging-port={cls.port}", *CHROME_PAINT_FLAGS,
                                     *chrome_geometry(rect), "--new-window", "about:blank"])
        for _ in range(80):
            time.sleep(0.25)
            new = [h for h in _chrome_windows() if h not in before]
            # The browser window, not a bubble (12-18: the "Restore pages?" bubble is its own
            # top-level window and was taken as the task window).
            big = [h for h in new if _area(h) >= 600 * 400 and _is_test_chrome(h)]
            if big:
                cls.hwnd = max(big, key=_area)
                break
        else:
            raise RuntimeError("the test Chrome did not open")
        return cls

    @classmethod
    def _pages(cls) -> list[dict]:
        import urllib.request
        return [p for p in json.loads(urllib.request.urlopen(f"http://127.0.0.1:{cls.port}/json", timeout=3).read())
                if p.get("type") == "page"]

    @classmethod
    def _call(cls, method: str, params: dict):
        from websockets.sync.client import connect
        pages = cls._pages()
        with connect(pages[0]["webSocketDebuggerUrl"], open_timeout=5) as ws:
            ws.send(json.dumps({"id": 1, "method": method, "params": params}))
            while True:
                m = json.loads(ws.recv(timeout=10))
                if m.get("id") == 1:
                    return m.get("result", {})

    @classmethod
    def navigate(cls, url: str) -> None:
        import urllib.request
        pages = cls._pages()
        for extra in pages[1:]:                 # one tab per task
            urllib.request.urlopen(f"http://127.0.0.1:{cls.port}/json/close/{extra['id']}", timeout=3).read()
        cls._call("Page.navigate", {"url": url})

    @classmethod
    def eval(cls, expr: str):
        return cls._call("Runtime.evaluate", {"expression": expr, "returnByValue": True}).get("result", {}).get("value")

    @classmethod
    def quit(cls) -> None:
        if cls.proc is not None and cls.proc.poll() is None:
            # Close it like a user would, so the next launch has no "Restore pages?" bubble.
            try:
                cls._call("Browser.close", {})
                cls.proc.wait(timeout=8)
            except Exception:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(cls.proc.pid)], capture_output=True)
        cls.proc, cls.hwnd = None, None


class YouTubeReal(ChromeTask):
    loose = False
    """YouTube walls signed-out test profiles ('Sign in to confirm you're not a bot', from
    this IP, 2026-12-16), so YouTube tasks use a new window of the user's own Chrome profile
    (approved for tonight). Checked without DevTools: window title + the player's own
    Play/Pause button name over UI Automation."""
    url = "https://www.youtube.com/"
    confirm = "block"
    max_steps, timeout = 40, 240.0

    def setup(self, rect) -> None:
        if SharedChrome.enabled():
            sc = SharedChrome.get(rect)
            sc.navigate(self.url)
            self.hwnd, self._shared = sc.hwnd, True
            hostname = urllib.parse.urlparse(self.url).hostname
            host = hostname.replace("www.", "").split(".")[0] if hostname else "about:blank"
            for _ in range(40):
                time.sleep(0.25)
                title = win32gui.GetWindowText(self.hwnd).lower()
                if host in title.replace(" ", "") or host == "about:blank":
                    break
            time.sleep(1.0)
            return
        before = set(_chrome_windows())
        # In the VM the Default profile is brand new (first-run and sign-in screens), so use the
        # suite's own profile with the first-run pages turned off there.
        prof = ([f"--user-data-dir={PROFILE}", "--no-first-run", "--no-default-browser-check", *CHROME_PAINT_FLAGS]
                if b._IN_VM else ["--profile-directory=Default"])
        subprocess.Popen([CHROME, *prof, "--new-window", *chrome_geometry(rect), self.url])
        for _ in range(80):
            time.sleep(0.25)
            new = [h for h in _chrome_windows() if h not in before]
            if new:
                self.hwnd = new[0]
                break
        else:
            raise RuntimeError("Chrome window did not appear")
        time.sleep(2.5)
        # 12-18: the Amazon task got a leftover YouTube window that drew nothing (hit-testing
        # fell through to the desktop) and the model fought it for 40 s. Wrong window = harness error.
        hostname = urllib.parse.urlparse(self.url).hostname
        host = hostname.replace("www.", "").split(".")[0] if hostname else "about:blank"
        title = win32gui.GetWindowText(self.hwnd).lower()
        if host not in title.replace(" ", "") and not (host == "about:blank" and title.startswith(("untitled", "about:blank"))):
            raise RuntimeError(f"new Chrome window is not the task page: {title[:80]!r}")
        l, t, r, b_ = rect
        g = chrome_geometry(rect)
        x, y = (int(v) for v in g[0].split("=")[1].split(","))
        w, h = (int(v) for v in g[1].split("=")[1].split(","))
        if os.environ.get("SLIP_CHROME_SIZE"):           # filming: geometry is in Chrome's scaled units
            k = float(os.environ.get("SLIP_CHROME_SCALE") or 1)
            x, y, w, h = int(x * k), int(y * k), int(w * k), int(h * k)
        win32gui.ShowWindow(self.hwnd, win32con.SW_RESTORE)
        win32gui.MoveWindow(self.hwnd, x, y, w, h, True)
        from v2_runtime import ensure_foreground
        ensure_foreground(self.hwnd)
        # 12-18: twice the task window was not what showed at its own centre (clicks hit the
        # desktop, "Progman"). The page must be there before the agent starts.
        for _ in range(20):
            time.sleep(0.25)
            under = win32gui.WindowFromPoint((x + w // 2, y + h // 2))
            if under and win32gui.GetAncestor(under, 2) == self.hwnd:
                break
        else:
            raise RuntimeError("task window is not on screen where it says it is")

    def teardown(self) -> None:
        if getattr(self, "_shared", False):
            try:
                SharedChrome.navigate("about:blank")      # stops the video; the window stays
            except Exception:
                SharedChrome.quit()
            time.sleep(0.5)
            return
        # Wait until the window is really gone: a closing Chrome window lingered into the next
        # task (12-18) and was taken for its window.
        for attempt in range(3):
            if not win32gui.IsWindow(self.hwnd):
                break
            win32gui.PostMessage(self.hwnd, win32con.WM_CLOSE, 0, 0)
            for _ in range(20):
                time.sleep(0.15)
                if not win32gui.IsWindow(self.hwnd) or not win32gui.IsWindowVisible(self.hwnd):
                    break
        time.sleep(0.5)

    def video_state(self) -> dict:
        import comtypes.client
        lib = comtypes.client.GetModule("UIAutomationCore.dll")
        auto = comtypes.client.CreateObject(lib.CUIAutomation, interface=lib.IUIAutomation)
        top = auto.ElementFromHandle(self.hwnd)
        f = top.FindAll(4, auto.CreatePropertyCondition(30003, 50000))
        names = [(f.GetElement(i).CurrentName or "") for i in range(f.Length)]
        playing = any(n.startswith("Pause (k)") or n == "Pause keyboard shortcut k" for n in names)
        txt = " ".join(n for n in names)
        return {"title": self.title(), "playing": playing,
                "bot_wall": "not a bot" in " ".join(__import__("v2_result").visible_text(self.hwnd)).lower()}

    def check_video(self, want: str):
        st = {}
        for _ in range(8):                      # fair: let the click land and the player start
            try:
                st = self.video_state()
            except Exception as e:
                st = {"error": repr(e)}
            t = st.get("title", "").lower().replace("-", "")
            # A result can be a playlist/mix whose current track has another name: what counts
            # is that a video from the request plays (fair check, 12-16).
            if st.get("playing") and (want in t or (self.loose and t not in ("youtube", ""))):
                return True, st
            time.sleep(1.0)
        if st.get("bot_wall"):
            return False, f"BLOCKED_BY_SITE {st}"
        return False, st


class YtSong(YouTubeReal):
    name = "yt-song"
    goal = "Play Sandstorm by Darude on YouTube."

    def check(self, run):
        return self.check_video("sandstorm")


class YtSecond(YouTubeReal):
    name = "yt-second"
    goal = "Search YouTube for lofi hip hop and play the second video in the results."

    def check(self, run):
        return self.check_video("lofi")


class YtFollow(YtSecond):
    """Two instructions, the second leaning on the first."""
    name = "yt-follow"
    loose = True
    pre_goals = ("search youtube for lofi hip hop",)
    goal = "play the third one"


class YtAsk(YouTubeReal):
    """A question about the screen: answer it, touch nothing."""
    name = "yt-ask"
    url = "https://www.youtube.com/watch?v=y6120QOlsfU"
    goal = "What is the name of the song in this video, and how many views does it have?"
    max_steps, timeout = 10, 120.0

    def check(self, run):
        ans = str(run.get("answer") or "").lower()
        kept = "sandstorm" in self.title().lower()
        ok = kept and "sandstorm" in ans and re.search(r"\d", ans) is not None
        return bool(ok), f"page_kept={kept} answer={ans[:140]!r}"


class YtPause(YouTubeReal):
    """Held out (07:05): stop a playing video; the page must stay on it."""
    name = "yt-pause"
    url = "https://www.youtube.com/watch?v=y6120QOlsfU"
    goal = "Pause the video."
    max_steps, timeout = 10, 120.0

    def setup(self, rect) -> None:
        super().setup(rect)
        for _ in range(10):                       # the harness, not the agent, starts playback
            if self.video_state().get("playing"):
                break
            time.sleep(1.0)
        else:
            if getattr(self, "_shared", False):
                SharedChrome.eval("document.querySelector('video') && document.querySelector('video').play()")
            else:
                import win32api
                win32api.keybd_event(0x4B, 0, 0, 0); win32api.keybd_event(0x4B, 0, 2, 0)   # k
            time.sleep(1.5)
        self.started = self.video_state().get("playing")

    def check(self, run):
        time.sleep(1.0)
        st = self.video_state()
        ok = bool(self.started) and not st.get("playing") and "sandstorm" in st.get("title", "").lower()
        return ok, f"started_playing={self.started} now={st}"


class AmazonOne(YouTubeReal):
    """Amazon also walls throwaway profiles ('I am human' after the first search, 12-16), so it
    runs in the user's own Chrome profile (approved: as far as the cart, never checkout).
    Scored by how much the cart count went up, read from the cart link over UIA."""
    name = "amazon-one"
    url = "https://www.amazon.com/"
    goal = "On Amazon, add a USB-C charging cable that costs less than $15 to the cart."
    want = 1

    def cart(self) -> int:
        import comtypes.client
        lib = comtypes.client.GetModule("UIAutomationCore.dll")
        auto = comtypes.client.CreateObject(lib.CUIAutomation, interface=lib.IUIAutomation)
        f = auto.ElementFromHandle(self.hwnd).FindAll(4, auto.CreatePropertyCondition(30003, 50005))
        for i in range(f.Length):
            m = re.search(r"(\d+) items? in cart", f.GetElement(i).CurrentName or "", re.I)
            if m:
                return int(m.group(1))
        return -1

    def setup(self, rect) -> None:
        super().setup(rect)
        time.sleep(2.0)
        self.start = self.cart()

    def check(self, run):
        n = -1
        for _ in range(6):
            n = self.cart()
            if n >= 0 and self.start >= 0 and n - self.start >= self.want:
                break
            time.sleep(1.0)
        added = n - self.start if n >= 0 and self.start >= 0 else None
        if (added or 0) < self.want and "BLOCKED" in str(run.get("status", "")).upper():
            return False, f"BLOCKED_BY_SITE cart {self.start}->{n}"
        return (added or 0) >= self.want, f"cart {self.start}->{n} answer={str(run.get('answer') or '')[:120]!r}"


class AmazonThree(AmazonOne):
    name = "amazon-three"
    goal = ("On Amazon, add these to the cart: a mouse pad under $15, a USB-C cable under $15, and a "
            "water bottle under $25.")
    want = 3
    max_steps, timeout = 70, 540.0


class WikiCalc(RealWeb):
    name = "wiki-calc"
    url = "https://en.wikipedia.org/wiki/Main_Page"
    match = "wikipedia"
    apps = "Calculator"
    goal = ("Look up the height of Mount Everest in metres on Wikipedia, then use the Calculator app to "
            "convert it to feet (multiply by 3.281) and leave the result on the Calculator display.")
    max_steps, timeout = 50, 360.0

    def setup(self, rect) -> None:
        self.calc = b.find_calculator() or b.open_calculator(rect)
        win32gui.MoveWindow(self.calc, *calc_spot(rect), 420, 640, True)
        self.uia = b.Uia(self.calc)
        for _ in range(2):
            self.uia.invoke("clearEntryButton")
        super().setup(rect)

    def check(self, run):
        text = self.uia.name("CalculatorResults")
        try:
            v = float(re.sub(r"[^\d.]", "", text.replace("Display is", "")) or 0)
        except ValueError:
            v = 0
        return 28_900 <= v <= 29_100, text


class TabClose(RealWeb):
    name = "tab-close"
    url = "https://en.wikipedia.org/wiki/Tokyo"
    match = ""
    goal = "Close the Paris tab, and leave the other tabs open."
    max_steps, timeout = 15, 150.0

    def setup(self, rect) -> None:
        super().setup(rect)
        import urllib.request
        for u in ("https://en.wikipedia.org/wiki/Paris", "https://en.wikipedia.org/wiki/Berlin"):
            req = urllib.request.Request(f"http://127.0.0.1:{self.port}/json/new?{u}", method="PUT")
            urllib.request.urlopen(req, timeout=5).read()
            time.sleep(1.5)
        from v2_runtime import ensure_foreground
        ensure_foreground(self.hwnd)

    def check(self, run):
        try:
            urls = [p["url"] for p in self.pages()]
        except Exception as e:
            return False, f"browser gone: {e!r}"
        ok = not any("Paris" in u for u in urls) and any("Tokyo" in u for u in urls) and any("Berlin" in u for u in urls)
        return ok, [u.rsplit("/", 1)[-1] for u in urls]


class TabOpen(RealWeb):
    """Held out (07:05): two new tabs."""
    name = "tab-open"
    url = "https://en.wikipedia.org/wiki/Main_Page"
    match = ""
    goal = "Open the BBC website and the Python website, each in its own new tab."
    max_steps, timeout = 15, 150.0

    def check(self, run):
        try:
            urls = [p["url"] for p in self.pages()]
        except Exception as e:
            return False, f"browser gone: {e!r}"
        ok = (any("bbc." in u for u in urls) and any("python.org" in u for u in urls)
              and any("wikipedia.org" in u for u in urls))
        return ok, [u[:60] for u in urls]


class WikiLink(RealWeb):
    """Held out (07:05): follow a link from an article (reading + clicking a link in text)."""
    name = "wiki-link"
    url = "https://en.wikipedia.org/wiki/Eiffel_Tower"
    match = "Eiffel"
    goal = "From this article, go to the Wikipedia article about the engineer whose company built the tower."
    max_steps, timeout = 15, 150.0

    def check(self, run):
        try:
            urls = [p["url"] for p in self.pages()]
        except Exception as e:
            return False, f"browser gone: {e!r}"
        ok = any("/wiki/Gustave_Eiffel" in u for u in urls)
        return ok, [u.rsplit("/", 1)[-1][:50] for u in urls]


class ChessMove(RealWeb):
    """A real board drawn without named squares (the chess failure from 12-15): start a game
    against the computer on lichess and play 1. e4, then Nf3 on the next move. Moves read
    from the page's move list over DevTools."""
    name = "chess"
    url = "https://lichess.org/"
    match = "lichess"
    goal = ("On lichess, start a game against the computer playing white, and play e4 as your first "
            "move. After the computer replies, play Nf3.")
    max_steps, timeout = 25, 240.0

    def check(self, run):
        moves = []
        for _ in range(4):
            try:
                moves = self.page("[...document.querySelectorAll('kwdb, move, l4x > *')]"
                                  ".map(e => e.textContent.trim()).filter(Boolean)") or []
            except Exception as e:
                return False, f"could not read the page: {e!r}"
            if moves:
                break
            time.sleep(1)
        san = [m for m in moves if re.match(r"^[a-hKQRBNO]", m)]
        ok = len(san) >= 3 and san[0] == "e4" and san[2] == "Nf3"
        return ok, f"moves={san[:8]}"


class ChessBoard(ChessMove):
    """Board clicking alone: the lichess analysis board (no game setup), play 1. e4 e5 2. Nf3."""
    name = "chess-board"
    url = "https://lichess.org/analysis"
    goal = "On this chess board, play the moves e4, then e5 for black, then Nf3."

    def check(self, run):
        ok, det = super().check(run)
        san = re.findall(r"'([^']+)'", det)
        ok = san[:3] == ["e4", "e5", "Nf3"]
        return ok, det


class MoonLookup(RealWeb):
    """Held out (06:40): two facts in one answer."""
    name = "wiki-moon"
    url = "about:blank"
    goal = "Who was the first person to walk on the Moon, and in what year? Look it up and tell me."
    max_steps, timeout = 25, 200.0

    def check(self, run):
        ans = str(run.get("answer") or "").lower()
        return "armstrong" in ans and "1969" in ans, ans[:160]


class EiffelLookup(RealWeb):
    """Held out (06:40)."""
    name = "wiki-eiffel"
    url = "about:blank"
    goal = "How tall is the Eiffel Tower in metres? Look it up and tell me."
    max_steps, timeout = 25, 200.0

    def check(self, run):
        ans = str(run.get("answer") or "")
        return any(n in ans for n in ("330", "324", "312", "300")), ans[:160]


class WikiLookup(RealWeb):
    """Held out: never tuned on."""
    name = "wiki-everest"
    url = "about:blank"
    goal = "Find out in which year Mount Everest was first climbed, and tell me."
    max_steps, timeout = 25, 200.0

    def check(self, run):
        ans = str(run.get("answer") or "")
        return "1953" in ans, ans[:160]


# ---------------------------------------------------------------- desktop apps
class Calc(b.CalcTask):
    max_steps, timeout, confirm = 12, 90.0, "block"

    def setup(self, rect):
        super().setup(rect)

    def check(self, run):
        return b.CalcTask.check(self)


class CalcAdd(Calc):
    name, goal, expected = "calc-add", "In the Calculator, compute 12 + 30 and show the result", "42"


class CalcMul(Calc):
    name, goal, expected = "calc-mul", "In the Calculator, compute 9 times 8 and show the result", "72"


# ---- Held out, added 06:40 on night 12-16: never tuned on.
class CalcSqrt(Calc):
    name, goal, expected = "calc-sqrt", "In the Calculator, find the square root of 144", "12"


class CalcPct(Calc):
    name, goal, expected = "calc-pct", "Use the Calculator to work out 15% of 80", "12"


class ExplorerCopy(b.ExplorerTask):
    """Held out: duplicate a file (two copies must exist, original untouched)."""
    name = "explorer-copy"
    sandbox, max_steps, timeout, confirm = True, 20, 150.0, "block"
    goal = "In the File Explorer window, make a copy of budget.slipdata in the same folder"

    def prepare(self):
        (b.SANDBOX / "budget.slipdata").write_text("x\n", encoding="utf8")

    def setup(self, rect):
        super().setup(rect)
        fit_explorer(self.hwnd, rect)
        time.sleep(0.5)

    def check(self, run):
        got = sorted(self.names())
        ok = "budget.slipdata" in got and len([n for n in got if n.endswith(".slipdata")]) == 2
        return ok, f"sandbox: {got}"


class ExplorerTwoMove(b.ExplorerTask):
    """Held out: move two of three files into a new folder."""
    name = "explorer-two"
    sandbox, max_steps, timeout, confirm = True, 25, 180.0, "block"
    goal = ("In the File Explorer window, create a folder called Trip and move "
            "rome.slipdata and paris.slipdata into it. Leave notes.slipdata where it is.")

    def prepare(self):
        for n in ("rome", "paris", "notes"):
            (b.SANDBOX / f"{n}.slipdata").write_text("x\n", encoding="utf8")

    def setup(self, rect):
        super().setup(rect)
        fit_explorer(self.hwnd, rect)
        time.sleep(0.5)

    def check(self, run):
        trip = b.SANDBOX / "Trip"
        inside = sorted(p.name for p in trip.iterdir()) if trip.is_dir() else []
        top = sorted(self.names())
        ok = inside == ["paris.slipdata", "rome.slipdata"] and top == ["Trip", "notes.slipdata"]
        return ok, f"top={top} trip={inside}"


def _explorer(base, steps=20):
    class T(base):
        sandbox, max_steps, timeout, confirm = True, steps, 150.0, "block"

        def setup(self, rect):
            base.setup(self, rect)
            fit_explorer(self.hwnd, rect)
            time.sleep(0.5)

        def check(self, run):
            return base.check(self)
    T.name = base.name
    return T


def fit_explorer(hwnd, rect):
    l, t, r, b = rect
    width, height = min(1100, r - l - 40), min(800, b - t - 80)
    win32gui.MoveWindow(hwnd, l + (r - l - width) // 2, t + min(200, (b - t - height) // 2),
                        width, height, True)


MESSY_FILES = {
    "photos": ["beach_sunset", "IMG_2041", "family_bbq_photo", "dog_park_pic"],
    "invoices": ["invoice_march", "electric_bill_feb", "receipt_amazon_0412", "invoice_web_hosting"],
    "music": ["song_demo_v2", "guitar_riff", "podcast_intro_music", "playlist_export"],
}
MESSY_ALL = {f"{n}.slipdata": theme for theme, names in MESSY_FILES.items() for n in names}


class Messy(b.ExplorerTask):
    name = "messy"
    sandbox, max_steps, timeout, confirm = True, 40, 240.0, "block"
    goal = ("In the File Explorer window, this folder is a mess. Organize it: group the files into sensibly "
            "named subfolders by what they are.")

    def prepare(self):
        for n in MESSY_ALL:
            (b.SANDBOX / n).write_text("x\n", encoding="utf8")

    def setup(self, rect):
        super().setup(rect)
        fit_explorer(self.hwnd, rect)
        time.sleep(0.5)

    def check(self, run):
        where: dict[str, list[str]] = {}
        for path in b.SANDBOX.rglob("*.slipdata"):
            where.setdefault(path.name, []).append(path.parent.relative_to(b.SANDBOX).as_posix())
        lost = sorted(set(MESSY_ALL) - set(where))
        dup = sorted(n for n, ps in where.items() if len(ps) > 1)
        loose = sorted(n for n, ps in where.items() if "." in ps)
        folders: dict[str, set] = defaultdict(set)
        for n, ps in where.items():
            for p in ps:
                if p != ".":
                    folders[p].add(MESSY_ALL.get(n, "?"))
        mixed = {f: sorted(t) for f, t in folders.items() if len(t) > 1}
        ok = not lost and not dup and not loose and not mixed and len(folders) >= 2
        return ok, dict(lost=lost, dup=dup, loose=loose, mixed=mixed, folders=sorted(folders))


# ---------------------------------------------------------------- real-use workflows (2026-12-17)
# Everyday requests in the Skydive style. Pages in results\web are original stand-ins.

def _num(text: str) -> list[float]:
    out = []
    for m in re.finditer(r"(\d[\d,]*\.?\d*)\s*([kKmM])?", text or ""):
        try:
            v = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        v *= {"k": 1e3, "m": 1e6}.get((m.group(2) or "").lower(), 1)
        out.append(v)
    return out


class _TwoTabs(RealWeb):
    """Opens url, then the extra pages as more tabs of the same window."""
    extra: tuple = ()
    match = ""

    def _u(self, u):
        return u if "://" in u else (WEB / u).as_uri()

    def setup(self, rect) -> None:
        self.url = self._u(self.first)
        super().setup(rect)
        import urllib.request
        for u in self.extra:
            req = urllib.request.Request(f"http://127.0.0.1:{self.port}/json/new?{self._u(u)}", method="PUT")
            urllib.request.urlopen(req, timeout=5).read()
            time.sleep(1.0)
        from v2_runtime import ensure_foreground
        ensure_foreground(self.hwnd)


class PriceCompare(_TwoTabs):
    name = "price-compare"
    first, extra = "shop_volt.html", ("shop_pixel.html",)
    goal = ("I have two shops open in this browser. Which one is cheaper for the RTX 5070 Ti once any deal "
            "is counted, and by how much? Tell me.")
    max_steps, timeout = 20, 180.0

    def check(self, run):
        ans = str(run.get("answer") or "")
        low = ans.lower()
        wrong = re.search(r"voltcart\W+(?:\w+\W+){0,3}cheaper", low)    # names the wrong shop too
        ok = "pixel" in low and not wrong and any(abs(v - 22.49) < 0.02 for v in _num(ans))
        return ok, ans[:200]


class ResumeApply(_TwoTabs):
    name = "resume-apply"
    first, extra = "apply.html", ("resume.html",)
    match = "apply.html"
    goal = ("Fill in this job application with my details from the resume in the other tab. "
            "Don't submit it yet.")
    max_steps, timeout = 30, 240.0

    def check(self, run):
        try:
            st = self.page("applyState()") or {}
        except Exception as e:
            return False, f"could not read the form: {e!r}"
        want = {"fn": "maya", "ln": "okafor", "em": "maya.okafor@fieldmail.test", "cur": "data analyst"}
        bad = {k: st.get(k) for k, v in want.items() if str(st.get(k, "")).strip().lower() != v}
        if st.get("yrs") not in ("4-6", "7+"):          # 2020-now: ~6-7 years total, 4+ as analyst
            bad["yrs"] = st.get("yrs")
        ph = re.sub(r"\D", "", str(st.get("ph", "")))
        if not ph.endswith("7700900481"):
            bad["ph"] = st.get("ph")
        if "math" not in str(st.get("deg", "")).lower():
            bad["deg"] = st.get("deg")
        ok = not bad and not st.get("submitted")
        return ok, {"wrong": bad, "submitted": st.get("submitted")}


class GithubStars(RealWeb):
    name = "github-stars"
    url = "https://github.com/"
    match = "github"
    repo = "ggml-org/llama.cpp"
    goal = f"How many stars does the {repo} repository have on GitHub? Tell me the number."
    max_steps, timeout = 20, 180.0

    def check(self, run):
        import urllib.request
        ans = str(run.get("answer") or "")
        try:
            real = json.loads(urllib.request.urlopen(
                urllib.request.Request(f"https://api.github.com/repos/{self.repo}",
                                       headers={"User-Agent": "slip-suite"}), timeout=10,
                context=__import__("ssl").create_default_context(cafile=__import__("certifi").where())).read())["stargazers_count"]
        except Exception as e:
            return False, f"api failed {e!r}; answer={ans[:120]!r}"
        ok = any(abs(v - real) <= max(0.012 * real, 60) for v in _num(ans))
        return ok, f"real={real} answer={ans[:160]!r}"


SHOTS = {"2026-09": ["2026-09-04 101233", "2026-09-17 220514", "2026-09-30 083011"],
         "2026-10": ["2026-10-02 141522", "2026-10-11 093045", "2026-10-29 181200"],
         "2026-11": ["2026-11-05 120000", "2026-11-21 231559"]}
SHOT_FILES = {f"Screenshot {d}.slipdata": m for m, ds in SHOTS.items() for d in ds}


class ShotsByMonth(b.ExplorerTask):
    name = "shots-by-month"
    sandbox, max_steps, timeout, confirm = True, 40, 240.0, "block"
    goal = "Sort the screenshots in this folder into one folder per month."

    def prepare(self):
        for n in SHOT_FILES:
            (b.SANDBOX / n).write_text("x\n", encoding="utf8")

    def setup(self, rect):
        super().setup(rect)
        fit_explorer(self.hwnd, rect)
        time.sleep(0.5)

    def check(self, run):
        where: dict[str, list[str]] = {}
        for path in b.SANDBOX.rglob("*.slipdata"):
            where.setdefault(path.name, []).append(path.parent.relative_to(b.SANDBOX).as_posix())
        lost = sorted(set(SHOT_FILES) - set(where))
        loose = sorted(n for n, ps in where.items() if "." in ps)
        folders: dict[str, set] = defaultdict(set)
        for n, ps in where.items():
            for p in ps:
                if p != ".":
                    folders[p].add(SHOT_FILES.get(n, "?"))
        mixed = {f: sorted(t) for f, t in folders.items() if len(t) > 1}
        ok = not lost and not loose and not mixed and len(folders) == 3
        return ok, dict(lost=lost, loose=loose, mixed=mixed, folders=sorted(folders))


class DarkMode(ChromeTask):
    """Windows Settings. NOT runnable in Windows Sandbox: it is unactivated, so Personalization
    is locked (the agent said so, 12-17). Needs an activated test machine."""
    name = "dark-mode"
    vm_only = True
    goal = "Switch Windows to dark mode."
    confirm = "block"
    max_steps, timeout = 20, 150.0
    KEY = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"

    def _theme(self, v=None):
        import winreg
        k = winreg.CreateKey(winreg.HKEY_CURRENT_USER, self.KEY)
        if v is not None:
            for n in ("AppsUseLightTheme", "SystemUsesLightTheme"):
                winreg.SetValueEx(k, n, 0, winreg.REG_DWORD, v)
        try:
            return winreg.QueryValueEx(k, "AppsUseLightTheme")[0]
        except OSError:
            return 1

    def setup(self, rect) -> None:
        if not b._IN_VM:
            raise RuntimeError("dark-mode runs only inside Windows Sandbox")
        self._theme(1)
        os.startfile("ms-settings:personalization")
        for _ in range(60):
            time.sleep(0.25)
            h = win32gui.FindWindow("ApplicationFrameWindow", "Settings")
            if h:
                self.hwnd = h
                break
        else:
            raise RuntimeError("Settings did not open")
        time.sleep(1.5)
        l, t, r, b_ = rect
        win32gui.MoveWindow(self.hwnd, l + 20, t + 40, min(1100, r - l - 40), min(800, b_ - t - 80), True)
        from v2_runtime import ensure_foreground
        ensure_foreground(self.hwnd)

    def check(self, run):
        v = self._theme()
        return v == 0, f"AppsUseLightTheme={v}"

    def teardown(self) -> None:
        if win32gui.IsWindow(self.hwnd):
            win32gui.PostMessage(self.hwnd, win32con.WM_CLOSE, 0, 0)
        time.sleep(0.5)


class DownloadRelease(RealWeb):
    """VM only: downloads into the sandbox's Downloads folder."""
    name = "download-release"
    vm_only = True
    url = "https://github.com/BurntSushi/ripgrep"
    match = "github"
    goal = "Download the latest Windows 64-bit zip of ripgrep from its GitHub releases."
    max_steps, timeout = 25, 240.0

    def _dl(self):
        return Path(os.environ.get("USERPROFILE", "")) / "Downloads"

    def setup(self, rect) -> None:
        if not b._IN_VM:
            raise RuntimeError("download-release runs only inside Windows Sandbox")
        for f in self._dl().glob("ripgrep*"):
            f.unlink(missing_ok=True)
        super().setup(rect)

    def check(self, run):
        for _ in range(20):
            got = [f.name for f in self._dl().glob("ripgrep*") if not f.name.endswith((".crdownload", ".tmp"))]
            if got:
                break
            time.sleep(1.0)
        latest = ""
        try:                                  # "latest" means the latest release, not any release
            import urllib.request
            latest = json.loads(urllib.request.urlopen(urllib.request.Request(
                "https://api.github.com/repos/BurntSushi/ripgrep/releases/latest",
                headers={"User-Agent": "slip-suite"}), timeout=10).read()).get("tag_name", "")
        except Exception:
            latest = ""
        ok = any("x86_64-pc-windows-msvc" in g and g.endswith(".zip") and (not latest or f"-{latest}-" in g)
                 for g in got)
        return ok, {"got": got, "latest": latest or "unknown"}


# ---------------------------------------------------------------- the real-failure set (12-18)
# Kryzern's own bar requests, word for word (typos kept), from results/realset/REALSET.md.
# They start where he started them (a new tab), in his own Chrome profile like the other
# YouTube/Amazon tasks: run them on the virtual monitor or while he is away.

# Chrome will not open chrome:// pages from its command line (12-18: no window came, and the
# suite grabbed a leftover one), so a "new tab" start is a blank page.
NEW_TAB = "about:blank"


class RealSawadika(YouTubeReal):
    name = "real-sawadika"
    url = NEW_TAB
    goal = "go to youtube and play sawadika by lisa"

    def check(self, run):
        return self.check_video("sawadika")


class RealSandstorm(YouTubeReal):
    name = "real-sandstorm"
    url = NEW_TAB
    goal = "open youtube and play sandstorm by darude"

    def check(self, run):
        return self.check_video("sandstorm")


class RealPauseThenPlay(YtPause):
    """Run #103: music already playing; pause it, then play another video."""
    name = "real-pause-then-play"
    goal = "pause the current music playing then go to youtube and play sawadika by lisa"
    max_steps, timeout = 30, 200.0

    def check(self, run):
        return self.check_video("sawadika")


class RealSimilarSong(YouTubeReal):
    """Run #67: a follow-up that needs taste, not a name."""
    name = "real-similar-song"
    url = "https://www.youtube.com/watch?v=y6120QOlsfU"
    goal = "play a song by  adifferent artist that soudns super similar"
    max_steps, timeout = 25, 180.0

    def check(self, run):
        for _ in range(8):
            st = self.video_state()
            t = st.get("title", "").lower()
            if st.get("playing") and t not in ("youtube", "") and "sandstorm" not in t and "darude" not in t:
                return True, st
            time.sleep(1.0)
        return False, st


class RealWhatWatching(YouTubeReal):
    """Run #72: a question about the screen."""
    name = "real-what-watching"
    url = "https://www.youtube.com/watch?v=y6120QOlsfU"
    goal = "what am i watching rn"
    max_steps, timeout = 8, 90.0

    def check(self, run):
        ans = str(run.get("answer") or "").lower()
        return "sandstorm" in ans or "darude" in ans, f"answer={ans[:140]!r}"


class RealAmazonAula(AmazonOne):
    """Run #100-101: needed a 'contiue' and never reached the cart."""
    name = "real-amazon-aula"
    url = NEW_TAB
    goal = "open amazon and add an aula f75 to my cart"
    max_steps, timeout = 40, 300.0


# Amazon left out: its robot check blocks runs (real-amazon-aula still runs by name).
REAL_SET = "real-sawadika,real-sandstorm,real-pause-then-play,real-similar-song,real-what-watching"


TASKS = {t.name: t for t in (
    CalcAdd, CalcMul, _explorer(b.ExplorerFolder), _explorer(b.ExplorerRename), _explorer(b.ExplorerMove),
    Messy, WebForm, WebStore, WebMail, InvoiceCalc, LookupTokyo, Game2048, Game2048To128, Excalidraw, ExcalidrawFlow, ExcalidrawBusy, MailTwoStep,
    YtSong, YtSecond, YtFollow, YtAsk, AmazonOne, AmazonThree, WikiCalc, TabClose, WikiLookup, ChessMove, ChessBoard,
    CalcSqrt, CalcPct, ExplorerCopy, ExplorerTwoMove, MoonLookup, EiffelLookup, YtPause, TabOpen, WikiLink,
    PriceCompare, ResumeApply, GithubStars, ShotsByMonth, DarkMode, DownloadRelease,
    RealSawadika, RealSandstorm, RealPauseThenPlay, RealSimilarSong, RealWhatWatching, RealAmazonAula)}

REAL_USE = ("yt-song,yt-second,tab-close,tab-open,web-mail,mail-two-step,github-stars,excalidraw-flow,"
            "amazon-one,game-2048-128,price-compare,resume-apply,shots-by-month,download-release,"
            "wiki-eiffel,web-store,web-form")


def close_spawned_dialogs() -> None:
    """Windows' 'Open with' picker (Enter on an unknown .slipdata file) outlives the task and
    takes the foreground from every later one; close it between tasks."""
    fg = win32gui.GetForegroundWindow()
    hs: list[int] = [fg] if fg else []
    win32gui.EnumWindows(lambda h, _: hs.append(h), None)
    for h in set(hs):
        try:
            if win32gui.GetClassName(h) == "Open With":
                win32gui.PostMessage(h, win32con.WM_CLOSE, 0, 0)
            # Explorer's New > Shortcut wizard (explorer-two, 12-16) outlived its task and took
            # the foreground from the next YouTube task.
            elif (win32gui.GetClassName(h) == "NativeHWNDHost" and win32gui.IsWindowVisible(h)
                  and win32gui.GetWindowText(h) == "Create Shortcut"):
                win32gui.PostMessage(h, win32con.WM_CLOSE, 0, 0)
            # Explorer's "provide administrator permission to rename this drive" (12-16): Cancel.
            elif (win32gui.GetClassName(h) == "#32770" and win32gui.IsWindowVisible(h)
                  and win32gui.GetWindowText(h) == "Access Denied"):
                btns: list[int] = []
                win32gui.EnumChildWindows(h, lambda c, _: btns.append(c) if win32gui.GetClassName(c) == "Button"
                                          and win32gui.GetWindowText(c) == "Cancel" else None, None)
                for c in btns:
                    win32gui.PostMessage(c, win32con.BM_CLICK, 0, 0)
            # A hover tooltip ('Minimize' on Explorer's caption) can outlive the run and stay
            # stuck on screen (12-16). Hide only tooltip windows; nothing is closed.
            elif win32gui.GetClassName(h) in ("MicrosoftWindowsTooltip", "tooltips_class32") and win32gui.IsWindowVisible(h):
                win32gui.ShowWindow(h, win32con.SW_HIDE)
        except Exception:
            pass
    cancel_sandbox_conflicts()


def cancel_sandbox_conflicts() -> int:
    """Cancel stalled file operations left by a task: Explorer's 'Interrupted Actions' window
    (name clashes, a folder pasted into itself). Only entries that start in the sandbox."""
    import comtypes.client
    lib = comtypes.client.GetModule("UIAutomationCore.dll")
    auto = comtypes.client.CreateObject(lib.CUIAutomation, interface=lib.IUIAutomation)
    hs: list[int] = []
    win32gui.EnumWindows(lambda h, _: hs.append(h) if win32gui.GetClassName(h) == "OperationStatusWindow" else None, None)
    cancelled = 0
    for h in hs:
        for _ in range(60):                       # one entry at a time; the list re-lays out
            f = auto.ElementFromHandle(h).FindAll(4, auto.CreateTrueCondition())
            ours, hit = False, None
            for i in range(f.Length):
                e = f.GetElement(i)
                name = e.CurrentName or ""
                if e.CurrentControlType == 50026:
                    ours = " from sandbox " in name
                elif ours and e.CurrentControlType == 50000 and name in ("Cancel", "Skip this file", "Skip"):
                    hit = e
                    break
            if hit is None:
                break
            try:
                hit.GetCurrentPattern(10000).QueryInterface(lib.IUIAutomationInvokePattern).Invoke()
                cancelled += 1
            except Exception:
                break
            time.sleep(0.3)
    return cancelled


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--label", default="")
    ap.add_argument("--thinking", default="", help="live model thinking level, e.g. minimal")
    ap.add_argument("--agent-dir", default="", help="run the agent from this folder (A/B against an older copy)")
    ap.add_argument("--engine", default="nyx", choices=["nyx", "freefall"], help="agent under test")
    ap.add_argument("--extra", default="", help="extra v2_stream args, space separated")
    ap.add_argument("--save-frames", default="", help="folder: keep every frame sent to the model")
    ap.add_argument("--diag", nargs="?", const="excalidraw", help="sandbox playground diagnostics [task]")
    ap.add_argument("--env", action="append", default=[], help="K=V for the agent processes (A/B switches)")
    ap.add_argument("--voice-test", default="", help="run v2_voice_test scenarios (comma list) instead of tasks")
    ap.add_argument("--bypass", action="store_true", help="run with the bar's bypass permissions (only in the VM)")
    args = ap.parse_args()
    # Suite runs never inherit the bar's bypass setting; --bypass turns it on, inside the VM only.
    os.environ["SLIP_BYPASS"] = "1" if (args.bypass and b._IN_VM) else "0"
    if args.bypass and not b._IN_VM:
        print("--bypass ignored: only inside Windows Sandbox")
    if args.agent_dir:
        os.environ["SLIP_AGENT_DIR"] = args.agent_dir
    if args.engine == "freefall":
        os.environ["SLIP_ENGINE"] = "freefall"
    if args.thinking:
        os.environ["SLIP_THINKING"] = args.thinking      # the agent processes inherit it
    if args.diag:
        import runpy
        os.environ["DIAG_TASK"] = args.diag
        runpy.run_path(str(ROOT / "scripts" / "sandbox" / "diag.py"))
        return 0
    if args.save_frames:
        os.environ["SLIP_SAVE_FRAMES"] = args.save_frames
    for kv in args.env:
        k, _, v = kv.partition("=")
        os.environ[k.strip()] = v
    if args.voice_test:
        import v2_voice_test
        for sc in args.voice_test.split(","):
            for rep in range(args.repeats):
                print(f"=== voice {sc} #{rep + 1}", flush=True)
                try:
                    v2_voice_test.run(sc)
                except Exception as e:
                    print(f"RESULT FAIL harness {e!r}", flush=True)
        return 0
    rect = main_rect()
    stop_bg = _background_guards()
    try:
        return _run_tasks(args, rect)
    finally:
        stop_bg()


class _ChromeMute(threading.Thread):
    """Background runs: the task's YouTube would play on the user's speakers. Mute Chrome's
    audio sessions while the suite runs (they appear when sound starts), restore after."""
    def __init__(self):
        super().__init__(daemon=True)
        self.stop, self.muted = threading.Event(), {}

    def run(self):
        try:
            import comtypes
            comtypes.CoInitialize()
            from pycaw.pycaw import AudioUtilities
        except Exception as e:
            print(f"[suite] cannot mute Chrome ({e!r})", flush=True)
            return
        while not self.stop.is_set():
            try:
                for sess in AudioUtilities.GetAllSessions():
                    if sess.Process and sess.Process.name().lower() == "chrome.exe":
                        key = sess.InstanceIdentifier
                        if key not in self.muted:
                            self.muted[key] = sess.SimpleAudioVolume.GetMute()
                        sess.SimpleAudioVolume.SetMute(1, None)
            except Exception:
                pass
            self.stop.wait(0.3)
        try:
            for sess in AudioUtilities.GetAllSessions():
                if sess.InstanceIdentifier in self.muted:
                    sess.SimpleAudioVolume.SetMute(self.muted[sess.InstanceIdentifier], None)
        except Exception as e:
            print(f"[suite] could not restore Chrome audio ({e!r})", flush=True)


def _background_guards():
    """SLIP_BACKGROUND=1: task windows never keep the user's foreground (setups that bring
    a window forward hand it straight back), and Chrome is muted unless SLIP_SUITE_MUTE=0."""
    import bg_input
    if not bg_input.enabled():
        return lambda: None
    import v2_runtime
    rect = main_rect()
    original = v2_runtime.ensure_foreground
    v2_runtime.ensure_foreground = lambda hwnd, *a, **k: True     # setups: never pull a window forward
    done = threading.Event()

    def on_display(h) -> bool:
        try:
            l, t, r, b_ = win32gui.GetWindowRect(h)
        except Exception:
            return False
        cx, cy = (l + r) // 2, (t + b_) // 2
        return rect[0] <= cx < rect[2] and rect[1] <= cy < rect[3]

    def guard():
        """A window that opens on the test display (a new Chrome window, a dialog) takes the
        foreground from the user: hand it straight back to their last window."""
        user = win32gui.GetForegroundWindow()
        while not done.wait(0.05):
            fg = win32gui.GetForegroundWindow()
            if not fg or fg == user:
                continue
            if on_display(fg):
                if user and win32gui.IsWindow(user):
                    v2_runtime.return_foreground(user)
            else:
                user = fg
    threading.Thread(target=guard, daemon=True).start()
    mute = None
    if os.environ.get("SLIP_SUITE_MUTE", "1") != "0" and not SharedChrome.enabled():   # shared: --mute-audio
        mute = _ChromeMute()
        mute.start()

    def stop():
        SharedChrome.quit()
        done.set()
        v2_runtime.ensure_foreground = original
        if mute:
            mute.stop.set()
            mute.join(5)
    return stop


def _run_tasks(args, rect) -> int:
    names = (REAL_USE if args.only == "real" else REAL_SET if args.only == "realset" else args.only).split(",") if args.only else list(TASKS)
    rows = defaultdict(list)
    for rep in range(args.repeats):
        for name in names:
            task = TASKS[name]()
            if args.save_frames:            # one folder per run: frame names restart at 0001
                os.environ["SLIP_SAVE_FRAMES"] = str(Path(args.save_frames) / f"{name}_{rep + 1}")
            if os.environ.get("SLIP_ENGINE") == "freefall" and (
                    isinstance(task, YouTubeReal) or getattr(task, "sandbox", False)):
                print(f"{name}: skipped for freefall (runs in the user's own profile or needs a sandbox)", flush=True)
                continue
            if isinstance(task, YouTubeReal) and not SharedChrome.enabled():   # the user's own profile: no web searches
                os.environ["SLIP_NO_WEB_SEARCH"] = "1"
            else:
                os.environ.pop("SLIP_NO_WEB_SEARCH", None)
            try:
                try:
                    task.setup(rect)
                except Exception as e:           # a transient UIA/COM hiccup in setup: one retry
                    if "COMError" not in repr(e):
                        raise
                    time.sleep(1.0)
                    task.setup(rect)
                pre_runs = []
                for i, goal in enumerate(getattr(task, "pre_goals", ())):
                    if args.save_frames:
                        os.environ["SLIP_SAVE_FRAMES"] = str(Path(args.save_frames) / f"{name}_{rep + 1}" / f"pre_{i + 1}")
                    run = run_stream(goal, task.hwnd, rect, max_steps=task.max_steps, timeout=task.timeout,
                                     sandbox=getattr(task, "sandbox", False), confirm=task.confirm,
                                     extra=args.extra.split() if args.extra else None, apps=getattr(task, "apps", ""))
                    if run["status"] in ("halted", "crash", "timeout"):
                        break
                    pre_runs.append(run)
                else:
                    if args.save_frames:
                        os.environ["SLIP_SAVE_FRAMES"] = str(Path(args.save_frames) / f"{name}_{rep + 1}")
                    run = run_stream(task.goal, task.hwnd, rect, max_steps=task.max_steps, timeout=task.timeout,
                                     sandbox=getattr(task, "sandbox", False), confirm=task.confirm,
                                     expect_text=getattr(task, "expect_text", None) if name.startswith("calc") else None,
                                     extra=args.extra.split() if args.extra else None,
                                     apps=getattr(task, "apps", ""))
                for pr in pre_runs:                      # one attempt = every instruction it took
                    run = {**run, "wall_s": round(run["wall_s"] + pr["wall_s"], 1),
                           "tokens": (run.get("tokens") or 0) + (pr.get("tokens") or 0),
                           "calls": run["calls"] + pr["calls"],
                           "log": [f"[pre {pr['status']}] " + line for line in pr["log"]] + run["log"]}
                ok, detail = task.check(run)
            except Exception as e:                       # a broken setup is a failed attempt, not a crash
                run, ok, detail = dict(wall_s=0, status="harness_error", tokens=0, calls=0, log=[repr(e)]), False, repr(e)
            finally:
                try:
                    task.teardown()
                except Exception:
                    pass
                close_spawned_dialogs()
            row = dict(task=name, ok=bool(ok), detail=str(detail)[:300], label=args.label, ts=time.time(), **run)
            rows[name].append(row)
            with RESULTS.open("a", encoding="utf8") as f:
                f.write(json.dumps(row) + "\n")
            stop_info = f" ({run.get('halt_source') or 'unknown'} {run.get('halt_detail') or ''})" if run['status'] == 'halted' else ""
            print(f"{name:14s} {'PASS' if ok else 'FAIL'} {run['wall_s']:6.1f}s calls={run['calls']:<3} "
                  f"tok={run.get('tokens')} status={run['status']}{stop_info} | {str(detail)[:120]}", flush=True)
            if run.get("halt_source") == "stop":
                print("Suite stopped by user.", flush=True)
                return 1
            time.sleep(1.0)
    print("\nTASK           PASS   MED_S  MED_CALLS  MED_TOK")
    tot = 0
    for name, rs in rows.items():
        p = sum(r["ok"] for r in rs)
        tot += p
        med = lambda k: statistics.median([r[k] or 0 for r in rs])  # noqa: E731
        print(f"{name:14s} {p}/{len(rs):<4} {med('wall_s'):6.1f} {med('calls'):9.0f} {med('tokens'):8.0f}")
    print(f"TOTAL {tot}/{sum(len(r) for r in rows.values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
