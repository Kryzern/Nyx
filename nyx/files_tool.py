"""files: folder/file moves for the folder a File Explorer window shows (SLIP_FILES_TOOL, default on).

12-17 shots-by-month: 0/2 in round 6. Sorting files through Explorer's UI took 20+ calls of
New-menu hunting, drags refused as "screen changed" and select-all/cut/paste into one folder.
This tool does the same moves directly, only inside the folder Explorer has open (and its
subfolders), never deletes and never overwrites. Explorer redraws itself afterwards, so the
user still sees every change happen in the window.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

TOOL: dict[str, Any] = {
    "name": "files",
    "description": "Only when the window is File Explorer: create folders and move or rename files "
                   "inside the folder it shows, in one call, instead of dragging and menus. "
                   "op=list shows what is there. op=mkdir names=[folders]. op=move names=[files or "
                   "folders] to=<folder inside it>. op=rename name=<old> new_name=<new>. Never deletes "
                   "or overwrites. Use names exactly as listed (with extensions).",
    "parameters": {"type": "OBJECT", "required": ["op"], "properties": {
        "op": {"type": "STRING", "description": "list | mkdir | move | rename"},
        "names": {"type": "ARRAY", "items": {"type": "STRING"},
                  "description": "mkdir: new folder names; move: names of files/folders to move"},
        "to": {"type": "STRING", "description": "move: destination folder name (relative to the shown folder)"},
        "name": {"type": "STRING", "description": "rename: current name"},
        "new_name": {"type": "STRING", "description": "rename: new name"},
    }},
}


def enabled() -> bool:
    return os.environ.get("SLIP_FILES_TOOL", "1") != "0"


def explorer_folder(hwnd: int) -> Path | None:
    """The folder a File Explorer window shows, or None (not Explorer / a virtual folder)."""
    try:
        import pythoncom
        import win32com.client
        import win32gui
        if win32gui.GetClassName(hwnd) not in ("CabinetWClass", "ExploreWClass"):
            return None
        pythoncom.CoInitialize()
        for w in win32com.client.Dispatch("Shell.Application").Windows():
            try:
                if int(w.HWND) != int(hwnd):
                    continue
                p = Path(str(w.Document.Folder.Self.Path))
                return p if p.is_dir() else None
            except Exception:
                continue
    except Exception:
        return None
    return None


def _inside(base: Path, rel: str) -> Path | None:
    rel = (rel or "").strip().strip("\"'")
    if not rel or os.path.isabs(rel) or ":" in rel:
        return None
    p = (base / rel).resolve()
    try:
        p.relative_to(base.resolve())
    except ValueError:
        return None
    return p if p != base.resolve() else None


def _find(base: Path, rel: str) -> Path | None:
    """An existing item; a name without its extension (Explorer hides them) matches by stem."""
    p = _inside(base, rel)
    if p is None or p.exists():
        return p
    same = [c for c in p.parent.iterdir() if c.stem.lower() == p.name.lower()] if p.parent.is_dir() else []
    return same[0] if len(same) == 1 else p


def _listing(base: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"folder": base.name, "folders": [], "files": []}
    for e in sorted(base.iterdir(), key=lambda e: e.name.lower()):
        if e.name.startswith(".") or e.name.lower() == "desktop.ini":
            continue
        if e.is_dir():
            inner = [c.name for c in sorted(e.iterdir())][:30]
            out["folders"].append({"name": e.name, "contains": inner})
        else:
            out["files"].append(e.name)
    out["files"] = out["files"][:200]
    return out


def run(base: Path, args: dict[str, Any]) -> dict[str, Any]:
    op = str(args.get("op") or "").lower().strip()
    names = [str(n) for n in (args.get("names") or []) if str(n).strip()]
    done: list[str] = []
    problems: list[str] = []
    if op == "list":
        return {"ok": True, "status": "listed", **_listing(base)}
    if op == "mkdir":
        for n in names:
            p = _inside(base, n)
            if p is None:
                problems.append(f"{n}: not a name inside {base.name}")
            elif p.is_dir():
                done.append(f"{n} already exists")
            elif p.exists():
                problems.append(f"{n}: a file has that name")
            else:
                p.mkdir(parents=True)
                done.append(f"made folder {n}")
    elif op == "move":
        dest = _inside(base, str(args.get("to") or ""))
        if dest is None:
            return {"ok": False, "status": "refused", "reason": "to must be a folder inside the shown folder"}
        if not dest.is_dir():
            return {"ok": False, "status": "refused", "reason": f"{args.get('to')} is not a folder (mkdir it first)"}
        for n in names:
            src = _find(base, n)
            if src is None or not src.exists():
                there = [c for c in base.rglob("*") if c.name.lower() == Path(n).name.lower()
                         or c.stem.lower() == Path(n).name.lower()]
                if len(there) == 1 and there[0].parent.resolve() == dest:
                    done.append(f"{n} is already in {dest.name}")
                else:
                    problems.append(f"{n}: not found" + (f" (it is in {there[0].parent.name})" if there else ""))
                continue
            if src == dest or dest.is_relative_to(src):
                problems.append(f"{n}: cannot move a folder into itself")
                continue
            target = dest / src.name
            if target.exists():
                problems.append(f"{n}: {dest.name} already has an item with that name")
                continue
            shutil.move(str(src), str(target))
            done.append(f"moved {n} -> {dest.relative_to(base.resolve()).as_posix()}")
    elif op == "rename":
        src = _find(base, str(args.get("name") or ""))
        new = str(args.get("new_name") or "").strip()
        if src is None or not src.exists():
            return {"ok": False, "status": "refused", "reason": f"{args.get('name')}: not found"}
        if not new or any(c in new for c in '\\/:*?"<>|'):
            return {"ok": False, "status": "refused", "reason": "new_name must be a plain name"}
        target = src.with_name(new)
        if target.exists():
            return {"ok": False, "status": "refused", "reason": f"{new} already exists"}
        src.rename(target)
        done.append(f"renamed {src.name} -> {new}")
    else:
        return {"ok": False, "status": "refused", "reason": "op must be list, mkdir, move or rename"}
    return {"ok": not problems and bool(done), "status": "done" if not problems else "partly",
            "did": done, **({"problems": problems} if problems else {}), "now": _listing(base)}


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        b = Path(d)
        for n in ("a 2026-09.txt", "b 2026-10.txt"):
            (b / n).write_text("x")
        assert run(b, {"op": "mkdir", "names": ["Sep", "Oct"]})["ok"]
        r = run(b, {"op": "move", "names": ["a 2026-09"], "to": "Sep"})
        assert r["ok"] and (b / "Sep" / "a 2026-09.txt").exists(), r
        assert not run(b, {"op": "move", "names": ["b 2026-10.txt"], "to": "..\\x"})["ok"]
        assert not run(b, {"op": "move", "names": ["..\\..\\etc"], "to": "Oct"})["ok"]
        assert not run(b, {"op": "mkdir", "names": ["C:\\evil"]})["ok"]
        assert not run(b, {"op": "move", "names": ["Sep"], "to": "Sep"})["ok"]
        assert run(b, {"op": "rename", "name": "Oct", "new_name": "October"})["ok"]
        assert not run(b, {"op": "rename", "name": "October", "new_name": "..\\x"})["ok"]
        print("ok", run(b, {"op": "list"}))
