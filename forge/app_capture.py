"""Label screenshots of real programs with the names and boxes they report to Windows (UI Automation).

Everything runs on a private desktop: no window appears on the user's screen and no mouse or key input is sent.
Programs start with a clean profile, never the user's own files. Only tabs and menus are opened, through UI
Automation patterns; buttons are never pressed. `python app_capture.py APP` starts itself again on that desktop.
"""
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time

OUT = Path(os.environ.get("NYX_DATA","D:/nyx_data"))/"ownapps"
FREE_MB = 900                                   # Stop before the GPU is full: a training run may share it

VS = Path("C:/Program Files/Microsoft Visual Studio/18/Community/Common7/IDE/devenv.exe")


def visual_studio(work):
    """A separate instance with its own settings, on a throwaway project."""
    (work/"sample.cpp").write_text("#include <iostream>\n\nint main()\n{\n    int total = 0;\n    for (int i = 0; i < 10; ++i)\n"
                                   "        total += i;\n    std::cout << total << std::endl;\n    return 0;\n}\n")
    return [str(VS),"/RootSuffix","NyxCapture","/NoSplash",str(work/"sample.cpp")],None


def studio(pid):
    """The automation object of exactly the instance this script started."""
    import pythoncom
    import win32com.client
    table = pythoncom.GetRunningObjectTable()
    for name in table:
        text = name.GetDisplayName(pythoncom.CreateBindCtx(0),None)
        if text.startswith("!VisualStudio.DTE") and text.endswith(f":{pid}"):
            return win32com.client.Dispatch(table.GetObject(name).QueryInterface(pythoncom.IID_IDispatch))


def studio_toolbars(pid):
    """It can show any of its toolbars without a click."""
    return [b for b in studio(pid).CommandBars if b.Type==0 and b.Name!="Standard"]


def shuffle_studio(pid,rng,state):
    bars = state.setdefault("bars",None) or studio_toolbars(pid)
    state["bars"] = bars
    pick = set(rng.sample(range(len(bars)),min(len(bars),rng.randint(3,9))))
    shown = []
    for i,b in enumerate(bars):
        try:
            if bool(b.Visible)!=(i in pick):
                b.Visible = i in pick
            if i in pick:
                shown.append(b.Name)
        except Exception:                       # Some toolbars exist only while their editor is open
            pass
    return shown


def obs(work):
    """A portable copy: its own empty profile, never the installed one with real scenes and stream keys."""
    home = OUT/"_obs"
    if not (home/"portable_mode.txt").exists():
        raise FileNotFoundError("Copy OBS here first and add portable_mode.txt")
    return [str(home/"bin/64bit/obs64.exe"),"--portable","--multi","--disable-updater","--disable-missing-files-check"],home/"bin/64bit"


def bambu(work):
    return ["C:/Program Files/Bambu Studio/bambu-studio.exe","--datadir",str(work)],None


APPS = dict(vs=(visual_studio,shuffle_studio),obs=(obs,None),bambu=(bambu,None))


def gpu_free():
    out = subprocess.run(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],
                         capture_output=True,text=True,creationflags=0x08000000).stdout
    return int(out.split()[0])


def outside(app):
    """Create the private desktop and run this script again inside it."""
    user = ctypes.WinDLL("user32",use_last_error=True)
    user.CreateDesktopW.restype = ctypes.c_void_p
    user.CloseDesktop.argtypes = [ctypes.c_void_p]
    name = f"NyxCapture{os.getpid()}"
    desk = user.CreateDesktopW(name,None,None,0,0x01FF,None)
    if not desk:
        raise ctypes.WinError(ctypes.get_last_error())
    folder = OUT/app
    folder.mkdir(parents=True,exist_ok=True)
    # subprocess ignores STARTUPINFO.lpDesktop, so this goes through CreateProcess itself.
    import win32event, win32process
    start = win32process.STARTUPINFO()
    start.lpDesktop = name
    line = subprocess.list2cmdline([sys.executable,"-X","utf8","-B","-u",os.path.abspath(__file__),app,"--inside",*sys.argv[2:]])
    try:
        p,_,_,_ = win32process.CreateProcess(None,line,None,None,False,0x08000000,None,None,start)
        win32event.WaitForSingleObject(p,win32event.INFINITE)
    finally:
        user.CloseDesktop(desk)
    print((folder/"log.txt").read_text(encoding="utf8")[-3000:])


def where():
    """Name of the desktop this thread is on."""
    user = ctypes.windll.user32
    user.GetThreadDesktop.restype = ctypes.c_void_p
    user.GetUserObjectInformationW.argtypes = [ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD,ctypes.c_void_p]
    text = ctypes.create_unicode_buffer(128)
    user.GetUserObjectInformationW(user.GetThreadDesktop(ctypes.windll.kernel32.GetCurrentThreadId()),2,text,256,None)
    return text.value


class Eyes:
    """Read a window's controls in one cached call, and its pixels."""
    def __init__(self):
        import comtypes.client
        comtypes.client.GetModule("UIAutomationCore.dll")
        from comtypes.gen import UIAutomationClient as U
        self.U,self.ui = U,comtypes.client.CreateObject("{ff48dba4-60ef-4201-aa87-54103eef594e}",interface=U.IUIAutomation)
        self.request = self.ui.CreateCacheRequest()
        for p in (U.UIA_NamePropertyId,U.UIA_HelpTextPropertyId,U.UIA_BoundingRectanglePropertyId,U.UIA_ControlTypePropertyId,
                  U.UIA_IsOffscreenPropertyId,U.UIA_IsEnabledPropertyId,U.UIA_ClassNamePropertyId):
            self.request.AddProperty(p)
        self.request.TreeScope = U.TreeScope_Subtree

    def controls(self,hwnd):
        root = self.ui.ElementFromHandleBuildCache(hwnd,self.request)
        out,stack = [],[(root,0)]
        while stack:
            e,depth = stack.pop()
            r = e.CachedBoundingRectangle
            out.append(dict(name=e.CachedName or "",help=e.CachedHelpText or "",type=e.CachedControlType,box=[r.left,r.top,r.right,r.bottom],
                            off=bool(e.CachedIsOffscreen),on=bool(e.CachedIsEnabled),cls=e.CachedClassName or "",depth=depth))
            kids = e.GetCachedChildren()
            if kids:
                stack += [(kids.GetElement(i),depth+1) for i in range(kids.Length)]
        return out


# First-run questions only, by exact name. Nothing else is ever pressed.
SETUP = ("Skip and add accounts later.","Not now, maybe later.","Start Visual Studio")


def skip_setup(eyes,hwnd):
    U = eyes.U
    for name in SETUP:
        e = eyes.ui.ElementFromHandle(hwnd).FindFirst(U.TreeScope_Descendants,eyes.ui.CreateAndCondition(
            eyes.ui.CreatePropertyCondition(U.UIA_NamePropertyId,name),
            eyes.ui.CreatePropertyCondition(U.UIA_ControlTypePropertyId,U.UIA_ButtonControlTypeId)))
        if e:
            e.GetCurrentPattern(U.UIA_InvokePatternId).QueryInterface(U.IUIAutomationInvokePattern).Invoke()
            print("PRESSED",name,flush=True)
            return True


def picture(hwnd,way=2):
    """PrintWindow with full content. `way` is its flag, or None to copy the window's own surface."""
    from PIL import Image
    import win32gui, win32ui
    l,t,r,b = win32gui.GetWindowRect(hwnd)
    dc = win32gui.GetWindowDC(hwnd)
    src = win32ui.CreateDCFromHandle(dc)
    mem,bmp = src.CreateCompatibleDC(),win32ui.CreateBitmap()
    bmp.CreateCompatibleBitmap(src,r-l,b-t)
    mem.SelectObject(bmp)
    if way is None:
        mem.BitBlt((0,0),(r-l,b-t),src,(0,0),0xCC0020)
    else:
        ctypes.windll.user32.PrintWindow(hwnd,mem.GetSafeHdc(),way)
    im = Image.frombuffer("RGB",(r-l,b-t),bmp.GetBitmapBits(True),"raw","BGRX",0,1)
    win32gui.DeleteObject(bmp.GetHandle()); mem.DeleteDC(); src.DeleteDC(); win32gui.ReleaseDC(hwnd,dc)
    return im,(l,t)


def windows():
    """Visible top-level windows of this private desktop only."""
    import win32gui
    found = []
    user = ctypes.windll.user32
    kind = ctypes.WINFUNCTYPE(ctypes.c_bool,wintypes.HWND,wintypes.LPARAM)
    user.GetThreadDesktop.restype = ctypes.c_void_p
    user.EnumDesktopWindows.argtypes = [ctypes.c_void_p,kind,ctypes.c_void_p]
    desk = user.GetThreadDesktop(ctypes.windll.kernel32.GetCurrentThreadId())
    def add(h,_):
        if win32gui.IsWindowVisible(h):
            l,t,r,b = win32gui.GetWindowRect(h)
            if r-l>300 and b-t>200:
                found.append((h,win32gui.GetWindowText(h),(l,t,r,b)))
        return True
    user.EnumDesktopWindows(desk,kind(add),0)
    return found


BUTTONS = (50000,50002,50003,50011,50013,50019,50031,50046)     # Things with a face: buttons, checks, tabs, menus


def drawn(im,controls):
    """Share of small named buttons that show something. A window that has not repainted scores near zero."""
    W,H = im.size
    grey,seen = im.convert("L"),[]
    for x in controls:
        l,t,r,b = x["box"]
        if x["name"] and x["on"] and not x["off"] and x["type"] in BUTTONS and 9<r-l<200 and 9<b-t<80 and l>=0 and t>=0 and r<=W and b<=H:
            lo,hi = grey.crop((l+2,t+2,r-2,b-2)).getextrema()
            seen.append(hi-lo>25)
    return sum(seen)/len(seen) if len(seen)>5 else 0.


def save(folder,eyes,hwnd,n,wait=6):
    """Keep a screen only once its buttons are really in the picture."""
    start,best = time.time(),(0.,None,None,None)
    while time.time()-start<wait and best[0]<.93:
        time.sleep(.4)
        controls,at = eyes.controls(hwnd),None
        for way in (2,0,None):
            im,at = picture(hwnd,way)
            if os.environ.get("NYX_DEBUG"):
                im.save(folder/f"debug-{n}-{way}.png")
            here = [dict(x,box=[x["box"][0]-at[0],x["box"][1]-at[1],x["box"][2]-at[0],x["box"][3]-at[1]]) for x in controls]
            share = drawn(im,here)
            if share>best[0]:
                best = share,im,here,way
    share,im,here,way = best
    if share<.85:
        print("BLANK",n,"drawn %.2f"%share,"way",way,"after %.1fs"%(time.time()-start),flush=True)
        return False
    im.save(folder/f"{n:05d}.png",compress_level=1)
    (folder/f"{n:05d}.json").write_text(json.dumps(dict(size=im.size,controls=here)),encoding="utf8")
    print("SAVED",n,im.size,"named",sum(bool(x["name"]) and not x["off"] for x in here),"drawn %.2f"%share,"way",way,
          "after %.1fs"%(time.time()-start),flush=True)
    return True


def restarts(app,shots,folder):
    """Visual Studio paints fully only once per start here: one picture, then pick the next toolbars and size, and close."""
    import random
    import tempfile
    import win32gui
    launch,shuffle = APPS[app]
    eyes,rng = Eyes(),random.Random(int(time.time()))
    first = len(list(folder.glob("*.png")))
    for n in range(first,first+shots):
        if gpu_free()<FREE_MB:
            return print("STOP the GPU is too full",flush=True)
        work,start = Path(tempfile.mkdtemp(prefix="nyx_capture_")),time.time()
        cmd,_ = launch(work)
        proc = subprocess.Popen(cmd,cwd=work)
        try:
            main = None
            while time.time()-start<40 and not main:
                time.sleep(1)
                main = next((h for h,title,_ in windows() if title.startswith("sample.cpp")),None)
            if not main:
                print("NO WINDOW",[w[1] for w in windows()],flush=True)
                continue
            time.sleep(3)
            save(folder,eyes,main,n,wait=8)
            shown = shuffle(proc.pid,rng,{})
            size = rng.choice(((1280,720),(1440,900),(1600,900),(1920,1080),(1920,1200),(2560,1440)))
            placed = win32gui.GetWindowPlacement(main)
            win32gui.SetWindowPlacement(main,(placed[0],1,placed[2],placed[3],(40,40,40+size[0],40+size[1])))
            print("NEXT",size,shown,"took %.0fs"%(time.time()-start),flush=True)
            studio(proc.pid).Quit()             # A normal close remembers the layout
            proc.wait(20)
        except Exception as e:
            print("SESSION",repr(e)[:200],flush=True)
        finally:
            subprocess.run(["taskkill","/PID",str(proc.pid),"/T","/F"],capture_output=True)


def inside(app):
    ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    import tempfile
    import win32gui
    folder = OUT/app
    sys.stdout = sys.stderr = (folder/"log.txt").open("w",encoding="utf8",buffering=1)
    if not where().startswith("NyxCapture"):
        return print("STOP not on the private desktop but on",where())
    print("DESKTOP",where())
    print("GPU free MB",gpu_free(),flush=True)
    if gpu_free()<FREE_MB:
        return print("STOP the GPU is too full",flush=True)
    if app=="vs":
        return restarts(app,int(sys.argv[4]) if len(sys.argv)>4 else 3,folder)
    work = Path(tempfile.mkdtemp(prefix="nyx_capture_"))
    launch,shuffle = APPS[app]
    cmd,place = launch(work)
    job = ctypes.WinDLL("kernel32",use_last_error=True)
    proc = subprocess.Popen(cmd,cwd=place or work)                          # Inherits the private desktop
    try:
        eyes,start,limit = Eyes(),time.time(),float(sys.argv[3]) if len(sys.argv)>3 else 70
        seen = None
        while time.time()-start<limit:
            time.sleep(5)
            w = windows()
            if [x[:2] for x in w]!=seen:
                seen = [x[:2] for x in w]
                print("%.0fs"%(time.time()-start),"windows",[(x[1],x[2]) for x in w],"GPU free",gpu_free(),flush=True)
            for h,_,_ in w:
                try:
                    skip_setup(eyes,h)
                except Exception as e:
                    print("setup",repr(e)[:90],flush=True)
            if gpu_free()<FREE_MB:
                print("STOP the GPU is too full",flush=True)
                break
        import random
        import win32con
        shots = int(sys.argv[4]) if len(sys.argv)>4 else 8
        rng,state = random.Random(int(start)),{}
        first = len(list(folder.glob("*.png")))
        for n in range(first,first+shots):
            own = [w for w in windows() if w[1]]
            if not own or gpu_free()<FREE_MB:
                print("STOP",own,gpu_free(),flush=True)
                break
            h = max(own,key=lambda w:(w[2][2]-w[2][0])*(w[2][3]-w[2][1]))[0]
            size = rng.choice(((1280,720),(1440,900),(1600,900),(1920,1080),(1920,1200),(2560,1440)))
            if app!="vs":                       # Its surface goes white after a resize on a private desktop
                win32gui.ShowWindow(h,win32con.SW_SHOWNOACTIVATE)
                win32gui.SetWindowPos(h,0,0,0,*size,win32con.SWP_NOZORDER|win32con.SWP_NOACTIVATE)
            if shuffle:
                print("SHOWN",shuffle(proc.pid,rng,state),flush=True)
            time.sleep(1.2)
            save(folder,eyes,h,n)
    finally:
        subprocess.run(["taskkill","/PID",str(proc.pid),"/T","/F"],capture_output=True)      # Only what this script started
        print("CLOSED",flush=True)


if __name__=="__main__":
    (inside if "--inside" in sys.argv else outside)(sys.argv[1])
