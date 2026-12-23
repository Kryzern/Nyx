"""nyx-1 on real web apps: it does every click, from a plain instruction and the pixels alone.

A headless browser shows nothing on the user's screen and never touches the mouse. The script does the typing and
dragging; nyx-1 is told what to click and never sees the page's code. Each click is marked against the control's own
rectangle. After a miss the right control is clicked instead, so later steps are still fair, but the task counts as
failed. No accounts, and nothing is submitted.

    python bench/nyx1_tasks.py --dry            the right controls click themselves: proves the tasks work, needs no GPU
    python bench/nyx1_tasks.py --init <checkpoint> [--size 2560x1440]
"""
import argparse
import base64
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

from websockets.sync.client import connect

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results"/"nyx1_tasks"
PORT = 0                                        # Each run gets a free one
C,TYPE,KEY,DRAG,WAIT,TAP = "click","type","key","drag","wait","tap"

# (C, what nyx-1 is told, pattern for the control's own name). TAP and DRAG are fractions of the window, done by the script.
TASKS = dict(
    excalidraw=("https://excalidraw.com",[
        (C,"pick the tool for drawing boxes","^Rectangle"),(DRAG,.35,.35,.5,.5),
        (C,"pick the arrow tool","^Arrow"),(DRAG,.55,.42,.7,.42),
        (C,"undo the last thing I drew","^Undo"),
        (C,"pick the eraser","^Eraser"),
        (C,"open the main menu","^(Main menu|Menu)$|main-menu"),
        (C,"switch to dark mode","^Dark mode"),
        (C,"open the library panel","^Library")]),
    tldraw=("https://www.tldraw.com",[
        (C,"choose the rectangle tool","^Rectangle"),(DRAG,.3,.3,.45,.5),
        (C,"make the shape green","^Color . Green"),
        (C,"use a dotted outline","^Dash . Dotted"),
        (C,"make the lines extra large","^Size . (Extra large|XL)"),
        (C,"choose the sticky note tool","^Note"),
        (C,"undo","^Undo"),
        (C,"choose the hand tool for moving around","^Hand")]),
    drawio=("https://app.diagrams.net/?splash=0&ui=atlas",[
        (C,"open the Arrange menu","^Arrange$"),(KEY,"Escape"),
        (C,"zoom in","^Zoom in"),
        (C,"add a new page","^Insert page"),
        (C,"insert a table","^Table$"),(KEY,"Escape"),
        (C,"hide or show the format panel on the right","^Format"),
        (C,"make the editor full screen","^Fullscreen")]),
    desmos=("https://www.desmos.com/calculator",[
        (TYPE,"y=x^2"),
        (C,"add a new item to the list","^Add Item"),(KEY,"Escape"),
        (C,"zoom out on the graph","^Zoom Out"),
        (C,"open the graph settings","^Graph Settings"),(KEY,"Escape"),
        (C,"undo the last change","^Undo"),
        (C,"hide the expression list","^Hide Expression List"),
        (C,"zoom in on the graph","^Zoom In")]),
    geogebra=("https://www.geogebra.org/classic",[
        (C,"close the on-screen keyboard","^Close$"),
        (C,"choose the point tool","^mode-1$"),(TAP,.7,.4),
        (C,"choose the polygon tool","^mode-16$"),
        (C,"choose the circle tool","^mode-10$"),
        (C,"undo","^Undo"),
        (C,"zoom in","^Zoom In")]),
    stackedit=("https://stackedit.io/app",[
        (C,"skip the tour","^SKIP$"),
        (C,"say no to adding StackEdit to the home screen","^NO$"),
        (C,"make the text bold","^Bold"),
        (C,"insert a table","^Table"),
        (C,"start a numbered list","^Ordered list"),
        (C,"open the file explorer","^Toggle explorer"),
        (C,"hide the preview on the side","^Toggle side preview")]),
    jspaint=("https://jspaint.app",[
        (C,"choose the paint bucket","^Fill With Color"),
        (C,"choose the spray can","^Airbrush"),
        (C,"choose the eyedropper","^Pick Color"),
        (C,"choose the magnifying glass","^Magnifier"),
        (C,"choose the tool for typing words on the picture","^Text$"),
        (C,"open the Image menu","^Image$"),
        (C,"open the flip and rotate window","^Flip/Rotate")]),
    wikipedia=("https://en.wikipedia.org/wiki/Octopus",[
        (C,"open the talk page","^Discuss improvements"),(WAIT,3),
        (C,"go back to the article","^View the content page"),(WAIT,3),
        (C,"see the past versions of this page","^Past revisions"),(WAIT,3),
        (C,"click the search box","^Search Wikipedia"),(TYPE,"squid"),
        (C,"run the search","^Search$")]),
    mdn=("https://developer.mozilla.org/en-US/docs/Web/CSS/color",[
        (C,"open search","Search"),(KEY,"Escape"),
        (C,"change the color theme","Theme"),(KEY,"Escape"),
        (C,"show the JavaScript menu","^JavaScript$")]),
)

FIND = """(()=>{const want=new RegExp(%s,'i'),out=[];
const walk=root=>{for(const e of root.querySelectorAll('*')){if(e.shadowRoot)walk(e.shadowRoot);
 if(!e.matches('button,a,input,select,textarea,label,[role],[title],[aria-label],[data-tooltip],[data-testid],[alt],[data-mode],[mode],.menu-button,.tool,.toolbar_button'))continue;
 const names=[e.getAttribute('aria-label'),e.title,e.getAttribute('data-original-title'),e.getAttribute('data-testid'),e.alt,e.getAttribute('mode')&&'mode-'+e.getAttribute('mode'),e.placeholder,(e.innerText||'').trim().slice(0,60)];
 if(!names.some(n=>n&&want.test(n.trim())))continue;
 const r=e.getBoundingClientRect(),s=getComputedStyle(e);
 if(r.width<5||r.height<5||r.x<0||r.y<0||r.right>innerWidth+1||r.bottom>innerHeight+1||s.visibility=='hidden'||s.opacity=='0')continue;
 let top=(e.getRootNode().elementFromPoint||document.elementFromPoint).call(e.getRootNode().elementFromPoint?e.getRootNode():document,r.x+r.width/2,r.y+r.height/2);
 const label=e.tagName=='INPUT'&&e.closest('label');
 if(!top||!(e.contains(top)||top.contains(e)&&top.getBoundingClientRect().width<r.width*3||label&&label.contains(top)))continue;
 const q=label?label.getBoundingClientRect():r;
 if(q.width*q.height>innerWidth*innerHeight*.15)continue;
 out.push([q.x,q.y,q.right,q.bottom,names.find(n=>n&&want.test(n.trim())).trim().slice(0,60)]);}};
walk(document);return JSON.stringify(out);})()"""
NAMES = FIND%json.dumps(".")


class Page:
    def __init__(self,url,size):
        t = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/json/new?about:blank",method="PUT")))
        self.ws,self.k,self.size = connect(t["webSocketDebuggerUrl"],max_size=None),0,size
        self.do("Emulation.setDeviceMetricsOverride",width=size[0],height=size[1],deviceScaleFactor=1,mobile=False)
        self.do("Emulation.setFocusEmulationEnabled",enabled=True)
        self.do("Page.navigate",url=url)

    def do(self,method,**params):
        self.k += 1
        self.ws.send(json.dumps(dict(id=self.k,method=method,params=params)))
        while True:
            try:
                r = json.loads(self.ws.recv(timeout=12))
            except TimeoutError:
                raise TimeoutError(method+" "+str(params)[:80]) from None
            if r.get("id")==self.k:
                return r.get("result",r)

    def find(self,pattern):
        r = self.do("Runtime.evaluate",expression=pattern if pattern is NAMES else FIND%json.dumps(pattern),returnByValue=True)
        return json.loads(r["result"].get("value") or "[]")

    def png(self):
        return base64.b64decode(self.do("Page.captureScreenshot",format="png")["data"])

    def mouse(self,kind,x,y,**more):
        self.do("Input.dispatchMouseEvent",type=kind,x=x,y=y,**more)

    def click(self,x,y):
        self.mouse("mouseMoved",x,y)
        self.mouse("mousePressed",x,y,button="left",clickCount=1)
        self.mouse("mouseReleased",x,y,button="left",clickCount=1)

    def drag(self,a,b,c,d):
        w,h = self.size
        a,b,c,d = a*w,b*h,c*w,d*h
        self.mouse("mouseMoved",a,b)
        self.mouse("mousePressed",a,b,button="left",buttons=1,clickCount=1)
        for i in range(1,9):
            self.mouse("mouseMoved",a+(c-a)*i/8,b+(d-b)*i/8,button="left",buttons=1)
        self.mouse("mouseReleased",c,d,button="left",clickCount=1)

    def key(self,name):
        code = dict(Escape=27,Enter=13)[name]
        for kind in ("keyDown","keyUp"):
            self.do("Input.dispatchKeyEvent",type=kind,key=name,code=name,windowsVirtualKeyCode=code)


def play(name,page,point,folder,wait,before=()):
    """One task. `point(png, words)` returns pixels, or None to let the right control click itself."""
    steps,n = TASKS[name][1],0
    page.do("Page.bringToFront")
    time.sleep(1)
    rows = []
    for s in steps:
        if s[0]==TYPE:
            page.do("Input.insertText",text=s[1])
        elif s[0]==KEY:
            page.key(s[1])
        elif s[0]==DRAG:
            page.drag(*s[1:])
        elif s[0]==TAP:
            page.click(s[1]*page.size[0],s[2]*page.size[1])
        elif s[0]==WAIT:
            time.sleep(s[1])
        else:
            n += 1
            boxes = page.find(s[2])
            if not boxes:
                time.sleep(1.5)
                boxes = page.find(s[2])
            if not boxes:
                rows.append(dict(task=name,step=n,say=s[1],hit=None,names=[b[4] for b in page.find(NAMES)][:80]))
                (folder/f"{name}-{n}-lost.png").write_bytes(page.png())
                continue
            shot = page.png()
            at,ms = point(shot,s[1]) if point else (None,0)
            hit = at is None or any(b[0]<=at[0]<=b[2] and b[1]<=at[1]<=b[3] for b in boxes)
            b = min(boxes,key=lambda b:(b[2]-b[0])*(b[3]-b[1]))
            rows.append(dict(task=name,step=n,say=s[1],hit=hit,at=at,boxes=boxes,ms=ms,size=page.size,side=max(b[2]-b[0],b[3]-b[1])))
            if point:
                (folder/f"{name}-{n}-{'hit' if hit else 'MISS'}.png").write_bytes(shot)
                part = folder/"clicks.part"                 # The live page reads this while the test runs
                part.write_text(json.dumps([*before,*rows]))
                part.replace(folder/"clicks.json")
            page.click(*(at if hit and at else ((b[0]+b[2])/2,(b[1]+b[3])/2)))
        time.sleep(wait)
    (folder/f"{name}-end.png").write_bytes(page.png())
    return rows


def main(args):
    global PORT
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        PORT = s.getsockname()[1]
    size,folder = tuple(map(int,args.size.split("x"))),OUT/args.name
    folder.mkdir(parents=True,exist_ok=True)
    exe = next(Path.home().glob("AppData/Local/ms-playwright/chromium-*/*/chrome.exe"))
    profile = tempfile.TemporaryDirectory(prefix="nyx1_",ignore_cleanup_errors=True)
    chrome = subprocess.Popen([str(exe),"--headless=new",f"--remote-debugging-port={PORT}",f"--user-data-dir={profile.name}",
                               "--no-first-run","--mute-audio","--disable-gpu","--enable-unsafe-swiftshader",
                               f"--window-size={size[0]},{size[1]}","about:blank"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    def close():
        subprocess.run(["taskkill","/F","/T","/PID",str(chrome.pid)],capture_output=True)
    def late():
        print("ERROR out of time",flush=True)
        close()
        os._exit(1)
    guard = threading.Timer(args.limit,late)            # A stuck page must not leave a browser behind
    guard.daemon = True
    guard.start()
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json/version",timeout=1)
                break
            except OSError:
                time.sleep(.25)
        point = None
        if not args.dry:
            sys.path.insert(0,str(ROOT/"forge"))
            import torch
            from PIL import Image
            from phase11_train import ready
            p = ready(args.init)
            p.new.eval()
            def point(png,words):
                image = Image.open(io.BytesIO(png)).convert("RGB")
                t = time.perf_counter()
                p.look(image)
                xy = p.click(words)["xy"]
                p.forget()
                torch.cuda.synchronize()
                return [xy[0]*image.width,xy[1]*image.height],round((time.perf_counter()-t)*1000)
        names = args.only.split(",") if args.only else list(TASKS)
        pages = {n:Page(TASKS[n][0],size) for n in names}
        time.sleep(args.load)
        rows = []
        for n in names:
            try:
                some = play(n,pages[n],point,folder,args.wait,rows)
            except Exception as e:                      # One broken page must not end the test, but it must show
                some = [dict(task=n,step=0,say=repr(e)[:200],hit=None)]
            rows += some
            marked = [r for r in some if r["hit"] is not None]
            print("TASK",n,"right",sum(r["hit"] for r in marked),"of",len(marked),"FINISHED" if marked and all(r["hit"] for r in some) else "failed",
                  "| missed:",[r["say"] for r in marked if not r["hit"]],"| no such control:",
                  [(r["say"],r.get("names")) for r in some if r["hit"] is None],flush=True)
        (folder/"clicks.json").write_text(json.dumps(rows))
        marked = [r for r in rows if r["hit"] is not None]
        done = sum(all(r["hit"] for r in rows if r["task"]==n) for n in names)
        times = sorted(r["ms"] for r in marked)
        print("ALL",args.name,"clicks",sum(r["hit"] for r in marked),"of",len(marked),"tasks",done,"of",len(names),
              "median ms",times[len(times)//2] if times else None,"under 40 px",
              sum(r["hit"] for r in marked if r["side"]<40),"of",sum(r["side"]<40 for r in marked),flush=True)
    finally:
        guard.cancel()
        close()


if __name__=="__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--name",default="dry")
    a.add_argument("--dry",action="store_true")
    a.add_argument("--init",default="D:/nyx_data/phase12/keep/own3-219.pt")
    a.add_argument("--size",default="1920x1080")
    a.add_argument("--only")
    a.add_argument("--load",type=float,default=20)
    a.add_argument("--wait",type=float,default=.6)
    a.add_argument("--limit",type=float,default=100)
    main(a.parse_args())
