"""Run the Slipstream test suite inside Windows Sandbox, so the PC stays usable.

Usage (from scripts/RunTestsInSandbox.cmd):
    scripts/RunTestsInSandbox.cmd                      default set of web tests
    scripts/RunTestsInSandbox.cmd --only mail-two-step --repeats 2
    scripts/RunTestsInSandbox.cmd --keep-open ...      leave the sandbox open afterwards

The sandbox is a throwaway Windows with its own keyboard, mouse and screen: your input
never reaches it (unless you click inside its window). F:\\Slipstream is mapped in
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
    {m(ROOT, r"C:\SlipRoot\Slipstream", False)}
    {m(PY_REAL, str(PY_HOME), True)}
    {m(CHROME_DIR, str(CHROME_DIR), True)}
  </MappedFolders>
  <LogonCommand><Command>C:\\SlipRoot\\Slipstream\\scripts\\sandbox\\inside.cmd</Command></LogonCommand>
</Configuration>
"""


def sandbox_running() -> bool:
    out = subprocess.run(["tasklist", "/fi", "imagename eq WindowsSandboxRemoteSession.exe"],
                         capture_output=True, text=True).stdout
    return "WindowsSandboxRemoteSession" in out


def put_on_second_monitor() -> bool:
    import win32api
    import win32con
    import win32gui
    mons = [win32api.GetMonitorInfo(h[0]) for h in win32api.EnumDisplayMonitors()]
    other = next((m for m in mons if not m["Flags"] & 1), None)
    if other is None:
        return False
    found = []
    win32gui.EnumWindows(lambda h, _: found.append(h) if win32gui.IsWindowVisible(h)
                         and "Windows Sandbox" in win32gui.GetWindowText(h) else None, None)
    if not found:
        return False
    l, t, r, b = other["Work"]
    win32gui.ShowWindow(found[0], win32con.SW_RESTORE)
    win32gui.MoveWindow(found[0], l, t, r - l, b - t, True)
    win32gui.ShowWindow(found[0], win32con.SW_MAXIMIZE)
    return True


def main() -> int:
    args = sys.argv[1:]
    keep = "--keep-open" in args
    args = [a for a in args if a != "--keep-open"]
    suite_args = " ".join(args) or DEFAULT
    if any(c in suite_args for c in CANT_RUN):
        print("Note: the Calculator tests cannot run in Windows Sandbox (no Calculator app there).")
    if not Path(r"C:\Windows\System32\WindowsSandbox.exe").exists():
        print("Windows Sandbox is not installed.")
        return 1
    if sandbox_running():
        print("A Windows Sandbox is already open; only one can run at a time. Close it first.")
        return 1
    sys.path.insert(0, str(ROOT))
    from slip import KEY_TARGET
    import win32cred
    key = win32cred.CredRead(KEY_TARGET, win32cred.CRED_TYPE_GENERIC)["CredentialBlob"].decode("utf-16-le").strip()

    JOB.mkdir(parents=True, exist_ok=True)
    for f in ("status.txt", "run.log", "close_when_done"):
        (JOB / f).unlink(missing_ok=True)
    (JOB / "args.txt").write_text(suite_args + "\n", encoding="ascii")
    if not keep:
        (JOB / "close_when_done").write_text("1")
    key_file = JOB / "key.txt"
    key_file.write_text(key + "\n", encoding="ascii")
    wsb = JOB / "run.wsb"
    wsb.write_text(wsb_xml(), encoding="utf-8")
    print(f"Starting Windows Sandbox: {suite_args}")
    os.startfile(str(wsb))
    try:
        moved = False
        t0 = time.time()
        while key_file.exists() and time.time() - t0 < 240:
            if not moved:
                moved = put_on_second_monitor()
            time.sleep(1)
        if key_file.exists():
            print("The sandbox did not start within 4 minutes.")
            return 1
        if not moved:
            time.sleep(3)
            moved = put_on_second_monitor()
        print("Sandbox is up" + (" on your second monitor." if moved else ".") +
              " Tests are running in it; use your PC normally, just don't click inside the sandbox window.")
        last = ""
        while True:
            st = (JOB / "status.txt").read_text(errors="replace").strip() if (JOB / "status.txt").exists() else ""
            if st != last:
                print("  " + st.splitlines()[-1] if st else "", flush=True)
                last = st
            if st.endswith("finished"):
                break
            if not sandbox_running() and time.time() - t0 > 60:
                print("The sandbox closed before the tests finished.")
                break
            time.sleep(5)
    finally:
        key_file.unlink(missing_ok=True)   # never leave the key on disk
    log = (JOB / "run.log").read_text(encoding="utf-8", errors="replace") if (JOB / "run.log").exists() else ""
    tail = log[log.rfind("TASK "):] if "TASK " in log else log[-2000:]
    print("\n" + tail.strip())
    print(f"\nFull log: {JOB / 'run.log'}   Results: {ROOT / 'results' / 'v2_suite.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
