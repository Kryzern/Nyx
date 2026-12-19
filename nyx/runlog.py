"""One folder per run with everything that happened, so a bad run can be seen, not guessed.

results/runs/<YYYYmmdd_HHMMSS>_<slug>/
    meta.json        goal, model, brain, window, screen rect, SLIP_* switches, build stamp
    events.jsonl     every log line, tool call, tool result (as the model got it), token usage,
                     act phase timing, voice transcript; each with t = seconds since start
    frames/          every picture the model was shown, exactly as sent
    rec/             screen recording of the target monitor (our cursor included), ~4 fps,
                     unchanged frames skipped; rec/index.jsonl maps file -> t
    result.json      the run's outcome
    replay.json      what is needed to turn this run into a replay task
    index.html       the viewer (runview.py), rebuilt when the run ends

Switches: SLIP_RUNLOG=0 turns it off; SLIP_RUNLOG_FPS (default 4, 0 = no recording);
SLIP_RUNLOG_DIR moves the folder. Stays on this machine; nothing is uploaded.
Password fields are already hidden upstream (v2_stream._field_reading).
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parents[1]   # the repo; the code is in nyx/
_current: "RunLog | None" = None


def enabled() -> bool:
    return os.environ.get("SLIP_RUNLOG", "1") not in ("0", "false", "")


def current() -> "RunLog | None":
    return _current


def runs_dir() -> Path:
    return Path(os.environ.get("SLIP_RUNLOG_DIR") or (HERE / "results" / "runs"))


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return (s[:40].rstrip("-") or "run")


def _jsonable(value: Any, depth: int = 0) -> Any:
    """Tool args/results come as SDK objects, bytes, tuples: keep what reads as data."""
    if depth > 8:
        return str(value)[:200]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    if isinstance(value, dict):
        return {str(k): _jsonable(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v, depth + 1) for v in value]
    for attr in ("model_dump", "to_dict"):
        fn = getattr(value, attr, None)
        if callable(fn):
            try:
                return _jsonable(fn(), depth + 1)
            except Exception:
                pass
    return str(value)[:2000]


def _kind_of_line(line: str) -> str:
    """'[call 3] 1497ms | ...' -> 'call'; '[you] ...' -> 'you'; other lines -> 'log'."""
    m = re.match(r"\[([a-z][a-z0-9_ ?-]*?)(?: \d+)?\]", line.strip(), re.I)
    return m.group(1).strip().lower().replace(" ", "_") if m else "log"


class Recorder(threading.Thread):
    """Grabs the monitor the run works on a few times a second. A separate mss instance in its
    own thread, so it never waits on (or slows) the agent's own capture."""

    def __init__(self, folder: Path, rect: tuple[int, int, int, int], fps: float, t0: float) -> None:
        super().__init__(daemon=True, name="runlog-recorder")
        self.folder, self.rect, self.period, self.t0 = folder, rect, 1.0 / fps, t0
        self.stop_event = threading.Event()
        self.count = 0

    def run(self) -> None:
        try:
            import cv2
            import mss
            import numpy as np
        except Exception:
            return
        l, t, r, b = self.rect
        box = {"left": l, "top": t, "width": max(1, r - l), "height": max(1, b - t)}
        scale = min(1.0, 1600 / max(box["width"], 1), 1600 / max(box["height"], 1))
        last_thumb = None
        index = (self.folder / "index.jsonl").open("a", encoding="utf-8")
        try:
            with mss.MSS() as grabber:
                while not self.stop_event.is_set():
                    started = time.perf_counter()
                    try:
                        shot = np.asarray(grabber.grab(box))[:, :, :3]
                        thumb = cv2.resize(cv2.cvtColor(shot, cv2.COLOR_BGR2GRAY), (64, 36),
                                           interpolation=cv2.INTER_AREA).astype(np.int16)
                        if last_thumb is None or int(np.abs(thumb - last_thumb).max()) > 2:
                            last_thumb = thumb
                            if scale < 1.0:
                                shot = cv2.resize(shot, (int(box["width"] * scale), int(box["height"] * scale)),
                                                  interpolation=cv2.INTER_AREA)
                            ok, enc = cv2.imencode(".jpg", shot, [cv2.IMWRITE_JPEG_QUALITY, 62])
                            if ok:
                                self.count += 1
                                name = f"{self.count:05d}.jpg"
                                (self.folder / name).write_bytes(enc.tobytes())
                                index.write(json.dumps({"f": name, "t": round(started - self.t0, 3)}) + "\n")
                                index.flush()
                    except Exception:
                        pass
                    self.stop_event.wait(max(0.0, self.period - (time.perf_counter() - started)))
        finally:
            index.close()


class RunLog:
    def __init__(self, goal: str, *, meta: dict[str, Any] | None = None,
                 rect: tuple[int, int, int, int] | None = None) -> None:
        self.t0 = time.perf_counter()
        self.started = datetime.now()
        base = runs_dir()
        base.mkdir(parents=True, exist_ok=True)
        name = f"{self.started:%Y%m%d_%H%M%S}_{_slug(goal)}"
        folder, n = base / name, 1
        while folder.exists():
            n += 1
            folder = base / f"{name}_{n}"
        self.folder = folder
        (folder / "frames").mkdir(parents=True)
        self._lock = threading.Lock()
        self._events = (folder / "events.jsonl").open("a", encoding="utf-8")
        self.frames = 0
        self.closed = False
        self.goal = goal
        info = {"goal": goal, "started": self.started.isoformat(timespec="seconds"),
                "rect": list(rect) if rect else None,
                "switches": {k: v for k, v in sorted(os.environ.items()) if k.startswith(("SLIP_", "SLIPSTREAM_"))},
                "build": _build_stamp()}
        info.update(_jsonable(meta or {}))
        self.meta = info
        self._write("meta.json", info)
        self.replay(**{k: info.get(k) for k in ("window_title", "window_class", "exe", "voice", "brain", "model")})
        self.recorder: Recorder | None = None
        fps = float(os.environ.get("SLIP_RUNLOG_FPS", "4") or 0)
        if rect and fps > 0:
            (folder / "rec").mkdir()
            self.recorder = Recorder(folder / "rec", tuple(rect), fps, self.t0)
            self.recorder.start()

    # ---------------------------------------------------------------- writing
    def now(self) -> float:
        return round(time.perf_counter() - self.t0, 3)

    def _write(self, name: str, data: Any) -> None:
        try:
            (self.folder / name).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        except Exception:
            pass

    def event(self, kind: str, **data: Any) -> None:
        if self.closed:
            return
        row = {"t": self.now(), "kind": kind, **_jsonable(data)}
        try:
            with self._lock:
                self._events.write(json.dumps(row, ensure_ascii=False) + "\n")
                self._events.flush()
        except Exception:
            pass

    def line(self, text: str) -> None:
        if self.closed:
            return
        """Every agent log line ('[call 3] ...', '[you] ...', '[focus] ...')."""
        if not isinstance(text, str):
            text = str(text)
        if text.startswith("@@status "):
            try:
                self.event("status", **json.loads(text[9:]))
                return
            except Exception:
                pass
        self.event(_kind_of_line(text), text=text)

    def frame(self, jpeg: bytes, **meta: Any) -> str | None:
        """A picture exactly as the model got it."""
        if self.closed or not jpeg:
            return None
        self.frames += 1
        name = f"{self.frames:04d}_{'bg' if meta.get('background') else 'act'}.jpg"
        try:
            (self.folder / "frames" / name).write_bytes(jpeg)
        except Exception:
            return None
        self.event("frame", file=f"frames/{name}", **meta)
        return name

    def replay(self, **spec: Any) -> None:
        self._write("replay.json", {"goal": self.goal, **_jsonable(spec)})

    def close(self, outcome: dict[str, Any] | None = None) -> None:
        global _current
        if self.closed:
            return
        if outcome is not None:
            self.event("result", **_jsonable(outcome))
        self.closed = True
        if self.recorder is not None:
            self.recorder.stop_event.set()
            self.recorder.join(timeout=3)
        result = {"ended": datetime.now().isoformat(timespec="seconds"), "seconds": self.now(),
                  **_jsonable(outcome or {"status": "no_result"})}
        self._write("result.json", result)
        try:
            self._events.close()
        except Exception:
            pass
        if _current is self:
            _current = None
        try:
            import runview
            runview.build(self.folder)
            runview.build_index(self.folder.parent)
        except Exception as exc:                          # the viewer must never break a run
            self._write("viewer_error.txt", repr(exc))


class _Tee:
    """stdout stays exactly as it was (the bar reads @@ready/@@status from it); every finished
    line is also an event of the current run."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._buf = ""

    def write(self, text: str) -> int:
        n = self._inner.write(text)
        try:
            self._buf += text
            while "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                run = _current
                if run is not None and line.strip():
                    run.line(line)
        except Exception:
            pass
        return n

    def flush(self) -> None:
        self._inner.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def tee_stdout() -> None:
    import sys
    if not isinstance(sys.stdout, _Tee):
        sys.stdout = _Tee(sys.stdout)


def start(goal: str, **kwargs: Any) -> RunLog | None:
    """Begin the run's folder (closes a run left open by the same process)."""
    global _current
    if not enabled():
        return None
    if _current is not None and not _current.closed:
        _current.close({"status": "superseded"})
    try:
        _current = RunLog(goal, **kwargs)
        tee_stdout()
    except Exception:
        _current = None
    return _current


def _build_stamp() -> dict[str, str]:
    """No git here: the newest edit times of the files that make the agent."""
    out = {}
    for name in ("v2_stream.py", "v2_agent.py", "v2_runtime.py", "voice.py", "pointer.py"):
        p = Path(__file__).resolve().parent / name
        if p.exists():
            out[name] = datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds")
    return out
