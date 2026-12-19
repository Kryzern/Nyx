"""Run the Nyx test suite inside Windows Sandbox, so the PC stays usable.

Usage (from scripts/RunTestsInSandbox.cmd):
    scripts/RunTestsInSandbox.cmd                      default set of web tests
    scripts/RunTestsInSandbox.cmd --only mail-two-step --repeats 2
    scripts/RunTestsInSandbox.cmd --keep-open ...      leave the sandbox open afterwards

The sandbox is a throwaway Windows with its own keyboard, mouse and screen: your input
never reaches it (unless you click inside its window). The repo is mapped in
read-write (results come back), Python and Chrome read-only. Clipboard sharing is off.
The API key is handed over in a file the sandbox deletes as soon as it has read it.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JOB = ROOT / "results" / "sandbox_job"
PY_REAL = Path(r"C:\Users\ethan\AppData\Roaming\uv\python\cpython-3.12.14-windows-x86_64-none")
PY_HOME = Path(r"C:\Users\ethan\AppData\Roaming\uv\python\cpython-3.12-windows-x86_64-none")  # pyvenv.cfg home
CHROME_DIR = Path(r"C:\Program Files\Google\Chrome\Application")
DEFAULT = "--only web-form,mail-two-step,excalidraw,excalidraw-flow,game-2048 --label sandbox"
CANT_RUN = ("calc",)            # Windows Sandbox has no Calculator app


def wsb_xml() -> str:
    def m(host: Path, inside: str, ro: bool) -> str:
        return (f"<MappedFolder><HostFolder>{host}</HostFolder><SandboxFolder>{inside}</SandboxFolder>"
                f"<ReadOnly>{str(ro).lower()}</ReadOnly></MappedFolder>")
    return f"""<Configuration>
  <vGPU>Enable</vGPU>
  <Networking>Enable</Networking>
  <MemoryInMB>8192</MemoryInMB>
  <ClipboardRedirection>Disable</ClipboardRedirection>
  <AudioInput>Disable</AudioInput>
  <VideoInput>Disable</VideoInput>
  <PrinterRedirection>Disable</PrinterRedirection>
  <MappedFolders>
    {m(ROOT, "C:\\SlipRoot\\" + ROOT.name, False)}
    {m(PY_REAL, str(PY_HOME), True)}
    {m(CHROME_DIR, str(CHROME_DIR), True)}
  </MappedFolders>
  <LogonCommand><Command>C:\\SlipRoot\\{ROOT.name}\\scripts\\sandbox\\inside.cmd {ROOT.drive}</Command></LogonCommand>
</Configuration>
"""


def sandbox_running() -> bool:
    out = subprocess.run(["tasklist", "/fi", "imagename eq WindowsSandboxRemoteSession.exe", "/fo", "csv", "/nh"],
                         capture_output=True, text=True).stdout   # csv: the table view cuts the name at 25 chars
    return "WindowsSandboxRemoteSession" in out


def put_on_second_monitor() -> bool:
    """Fill the second monitor with the sandbox window (its screen size follows the window)."""
    import win32api
    import win32con
    import win32gui
    mons = [win32api.GetMonitorInfo(h[0]) for h in win32api.EnumDisplayMonitors()]
    other = next((m for m in mons if not m["Flags"] & 1), None)
    if os.environ.get("SLIP_SANDBOX_RECT"):             # e.g. the virtual 4K display, for filming
        other = {"Monitor": tuple(int(v) for v in os.environ["SLIP_SANDBOX_RECT"].split(","))}
    if other is None:
        return False
    found = []
    win32gui.EnumWindows(lambda h, _: found.append(h) if win32gui.IsWindowVisible(h)
                         and "Windows Sandbox" in win32gui.GetWindowText(h) else None, None)
    if not found:
        return False
    l, t, r, b = other["Monitor"]
    win32gui.ShowWindow(found[0], win32con.SW_RESTORE)
    win32gui.MoveWindow(found[0], l, t, r - l, b - t, True)
    win32gui.ShowWindow(found[0], win32con.SW_MAXIMIZE)
    return True


def status() -> str:
    f = JOB / "status.txt"
    return f.read_text(errors="replace").strip() if f.exists() else ""


def start_playground() -> bool:
    """Open the persistent sandbox (once). It stays open and runs queued jobs."""
    if sandbox_running():
        return True
    if not Path(r"C:\Windows\System32\WindowsSandbox.exe").exists():
        print("Windows Sandbox is not installed.")
        return False
    sys.path[:0] = [str(ROOT / "nyx"), str(ROOT / "bench")]
    from slip import KEY_TARGET
    import win32cred
    key = win32cred.CredRead(KEY_TARGET, win32cred.CRED_TYPE_GENERIC)["CredentialBlob"].decode("utf-16-le").strip()
    (JOB / "queue").mkdir(parents=True, exist_ok=True)
    for f in ("status.txt", "stop"):
        (JOB / f).unlink(missing_ok=True)
    key_file = JOB / "key.txt"
    key_file.write_text(key + "\n", encoding="ascii")
    wsb = JOB / "run.wsb"
    wsb.write_text(wsb_xml(), encoding="utf-8")
    print("Opening the sandbox playground on your second monitor...")
    os.startfile(str(wsb))
    try:
        t0 = time.time()
        while key_file.exists() and time.time() - t0 < 240:
            put_on_second_monitor()
            time.sleep(1)
        if key_file.exists():
            print("The sandbox did not start within 4 minutes.")
            return False
        for _ in range(10):
            put_on_second_monitor()
            time.sleep(1)
        while status() != "ready" and time.time() - t0 < 300:
            time.sleep(2)
    finally:
        key_file.unlink(missing_ok=True)   # never leave the key on disk
    print("Playground is up. Use your PC normally; just don't click inside the sandbox window.")
    return status() == "ready"


def main() -> int:
    args = sys.argv[1:]
    if args[:1] == ["--stop"]:
        (JOB / "stop").write_text("1")
        print("Asked the sandbox playground to shut down.")
        return 0
    if args[:1] == ["--open"]:
        return 0 if start_playground() else 1
    suite_args = " ".join(args) or DEFAULT
    if any(c in suite_args for c in CANT_RUN):
        print("Note: the Calculator tests cannot run in Windows Sandbox (no Calculator app there).")
    if not start_playground():
        return 1
    name = time.strftime("%Y%m%d-%H%M%S")
    q = JOB / "queue"
    (q / f"{name}.job").write_text(suite_args + "\n", encoding="ascii")
    print(f"Queued job {name}: {suite_args}")
    last = ""
    while not (q / f"{name}.done").exists():
        st = status()
        if st != last:
            print("  " + st, flush=True)
            last = st
        if not sandbox_running():
            print("The sandbox closed before the job finished.")
            return 1
        time.sleep(3)
    log = (q / f"{name}.log").read_text(encoding="utf-8", errors="replace") if (q / f"{name}.log").exists() else ""
    tail = log[log.rfind("TASK "):] if "TASK " in log else log[-2000:]
    print("\n" + tail.strip())
    print(f"\nFull log: {q / (name + '.log')}   Results: {ROOT / 'results' / 'v2_suite.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
