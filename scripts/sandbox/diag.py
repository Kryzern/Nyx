"""Diagnostics run inside the sandbox playground (v2_suite.py --diag [task] [names])."""
import sys, time, json, os
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[2] / _d) for _d in ("nyx", "bench", "tests")]
import win32gui
import v2_suite as v

task = os.environ.get("DIAG_TASK", "excalidraw")
names = os.environ.get("DIAG_NAMES", "Rectangle,Arrow,Text,Selection").split(",")
out = {"task": task}
rect = v.main_rect()
t = v.TASKS[task]()
t.setup(rect)
time.sleep(2)
out["chrome_rect"] = win32gui.GetWindowRect(t.hwnd)
import comtypes.client
lib = comtypes.client.GetModule("UIAutomationCore.dll")
api = comtypes.client.CreateObject(lib.CUIAutomation, interface=lib.IUIAutomation)
root = api.ElementFromHandle(t.hwnd)
for nm in names:
    found = root.FindAll(4, api.CreatePropertyCondition(30005, nm))
    rows = []
    for i in range(found.Length):
        e = found.GetElement(i)
        r = e.CurrentBoundingRectangle
        rows.append(dict(type=e.CurrentControlType, rect=(r.left, r.top, r.right, r.bottom),
                         off=e.CurrentIsOffscreen, cls=e.CurrentClassName))
    out[nm] = rows
# the agent's own control listing for the same window
try:
    from v2_runtime import V2Runtime  # noqa
except Exception as e:
    out["rt_err"] = repr(e)
t.teardown()
print("DIAG " + json.dumps(out, default=str))
