"""Practice sites in a headless Chrome, many at once. Each Run reads and acts the way Nyx does on a real window, and uses
Nyx's own code (nyx1_brain.Session, page_text) for what nyx-1 gets to read."""
import asyncio, base64, itertools, json, os, pathlib, random, shutil, subprocess, sys, tempfile, time
import aiohttp
from aiohttp import web

sys.path.insert(0, os.environ.get("NYX_DIR", "F:/Slipstream/nyx"))
import nyx1_brain as brain
import page_text
import row_names

HERE = pathlib.Path(__file__).parent
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
SIZES = [(2560, 1300), (3440, 1290), (1920, 950), (1536, 730), (1280, 800)]


class Browser:
    def __init__(self, apps, port=8910):
        self.apps, self.port, self.ids, self.waiting, self.proc = pathlib.Path(apps), port, itertools.count(1), {}, None

    async def __aenter__(self):
        app = web.Application()
        app.router.add_get("/kit.js", lambda r: web.Response(text=(HERE/"kit.js").read_text("utf8"), content_type="text/javascript"))
        app.router.add_get("/app/{name}.js", self.script)
        app.router.add_get("/{name}/{page}", self.page)
        self.runner = web.AppRunner(app, access_log=None)
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", self.port).start()
        self.profile = tempfile.mkdtemp(prefix="nyx_play_", dir="E:/nyx_night")
        self.proc = subprocess.Popen([CHROME, "--headless=new", "--remote-debugging-port=0", f"--user-data-dir={self.profile}", "--no-first-run", "--disable-extensions",
                                      "--disable-gpu", "--mute-audio", "--disable-background-timer-throttling", "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows",
                                      "--renderer-process-limit=16", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=0x4000 | 0x08000000)
        f = pathlib.Path(self.profile)/"DevToolsActivePort"
        for _ in range(200):
            try:                                            # Chrome may still be writing it
                at, path = f.read_text().split()
                break
            except (OSError, ValueError):
                await asyncio.sleep(.1)
        self.http = aiohttp.ClientSession()
        self.ws = await self.http.ws_connect(f"http://127.0.0.1:{at}{path}", max_msg_size=0)
        self.pump = asyncio.create_task(self.listen())
        return self

    async def __aexit__(self, *_):
        try:
            await asyncio.wait_for(self.send("Browser.close"), 5)
        except Exception:
            pass
        self.pump.cancel()
        await self.http.close()
        await self.runner.cleanup()
        try:
            self.proc.wait(8)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        await asyncio.sleep(.5)
        shutil.rmtree(self.profile, ignore_errors=True)     # made above, holds only this empty test profile

    async def script(self, r):
        f = self.apps/(pathlib.Path(r.match_info["name"]).name+".js")
        return web.Response(text=f.read_text("utf8"), content_type="text/javascript")

    async def page(self, r):
        return web.Response(content_type="text/html", text=f"""<!DOCTYPE html><html lang=en><head><meta charset=utf-8><title>.</title><style>body{{font:15px system-ui;margin:0}}#toast{{position:fixed;right:20px;bottom:20px;background:#333;color:#fff;padding:10px}}</style>
<script src=/kit.js></script><script>addEventListener('error',e=>NX.errors.push(String(e.message)))</script><script src="/app/{pathlib.Path(r.match_info['name']).name}.js"></script></head><body><div id=app></div></body></html>""")

    async def listen(self):
        async for m in self.ws:
            d = json.loads(m.data)
            f = self.waiting.pop(d.get("id"), None)
            if f and not f.done():
                f.set_result(d)

    async def send(self, method, session=None, limit=20, **params):
        i = next(self.ids)
        self.waiting[i] = f = asyncio.get_running_loop().create_future()
        await self.ws.send_json({"id": i, "method": method, "params": params, **({"sessionId": session} if session else {})})
        d = await asyncio.wait_for(f, limit)
        if "error" in d:
            raise RuntimeError(f"{method}: {d['error'].get('message')}")
        return d["result"]


class Tab:
    def __init__(self, b, target, session, title, page):
        self.b, self.target, self.session, self.title, self.page = b, target, session, title, page
        self.trail = [""]

    async def run(self, code, wait=True):
        d = await self.b.send("Runtime.evaluate", self.session, expression=code, awaitPromise=wait, returnByValue=True, userGesture=True)
        if "exceptionDetails" in d:
            e = d["exceptionDetails"]
            raise RuntimeError("page: "+str((e.get("exception") or {}).get("description") or e.get("text"))[:400])
        return d["result"].get("value")


class Run:
    """One task on one site. look() fills the Session as Nyx would; act() does what he asked."""
    def __init__(self, b, app, seed, noise="", size=None, new_first=True):
        self.b, self.app, self.seed, self.noise, self.size, self.new_first = b, app, seed, noise, size or SIZES[seed % len(SIZES)], new_first
        self.tabs, self.front, self.errors, self.steps = [], 0, [], 0

    async def open(self):
        self.context = (await self.b.send("Target.createBrowserContext"))["browserContextId"]
        first = await self.tab("_")
        info = await first.run(f"NX.errors.length ? {{errors: NX.errors}} : {{name: APP.name, domain: APP.domain, tabs: APP.tabs}}")
        if info.get("errors"):
            raise RuntimeError("page: "+"; ".join(info["errors"])[:400])
        self.domain, self.tabs = str(info.get("domain") or "example.org"), []
        for t in info["tabs"]:
            tab = first if not self.tabs else await self.tab(t["page"])
            tab.page, tab.title = t["page"], t["title"]
            await tab.run(f"document.title={json.dumps(t['title'])}; NX.boot({json.dumps(t['page'])})")
            self.tabs.append(tab)
        return self

    async def tab(self, page):
        t = (await self.b.send("Target.createTarget", url="about:blank", browserContextId=self.context))["targetId"]
        s = (await self.b.send("Target.attachToTarget", targetId=t, flatten=True))["sessionId"]
        await self.b.send("Page.enable", s)
        await self.b.send("Emulation.setDeviceMetricsOverride", s, width=self.size[0], height=self.size[1], deviceScaleFactor=1, mobile=False)
        await self.b.send("Emulation.setFocusEmulationEnabled", s, enabled=True)
        await self.b.send("Page.navigate", s, url=f"http://{self.app}.localhost:{self.b.port}/{self.app}/{page}?seed={self.seed}&noise={self.noise}")
        tab = Tab(self.b, t, s, "", page)
        for _ in range(200):
            try:
                if await tab.run("document.readyState=='complete' && typeof NX=='object' && location.host!='' && !!document.querySelector('#app')"):
                    return tab
            except RuntimeError:
                pass
            await asyncio.sleep(.03)
        raise RuntimeError("page did not load")

    async def close(self):
        try:
            await self.b.send("Target.disposeBrowserContext", browserContextId=self.context)
        except Exception:
            pass

    @property
    def now(self):
        return self.tabs[self.front]

    async def snap(self):
        t = self.now
        if t.page is None:
            return dict(menu=[], names=[["Edit:Search Google or type a URL", [0, 0, 1, 1]]], rows=[], links=[], title="New Tab", hash="", focus="", errors=[], busy=False)
        s = await t.run("NX.snap()")
        self.errors += s["errors"]
        told = row_names.tell_apart([(" ".join(n.replace(",", " ").split()), tuple(b)) for n, b in s["names"]], [(x[4], (x[1], x[0], x[3], x[2])) for x in s["rows"]+s["links"]])
        self.which = {}
        for i, n in enumerate(told):
            self.which.setdefault(n, i)
        s["names"] = list(self.which)
        if s["hash"] != t.trail[-1]:
            t.trail.append(s["hash"])
        return s

    def screen(self, s, old=()):
        """visible controls and page text, in Nyx's own form."""
        t = self.now
        where = f"{self.domain}/{t.page}{s['hash']}" if t.page else ""
        tabs, seen = [], set()
        for x in self.tabs:
            if x.title not in seen:
                seen.add(x.title)
                tabs.append("Tab:"+(x.title if len(x.title) <= 32 else brain_short(x.title)))
        page = [*(["Btn:Back"] if len(t.trail) > 1 else []), "Edit:Address and search bar", *s["names"], *tabs, "Btn:New Tab"]
        if self.new_first and old:
            page = [c for c in page if c not in old]+[c for c in page if c in old]
        text = [f'Address and search bar = "{where}"']
        for x in page_text.read([tuple(r) for r in s["rows"]], [tuple(r) for r in s["links"]]):
            text.append(x[:1500])
        out, used = [], 0
        for x in text:
            if used+len(x) > 4500:
                break
            out.append(x)
            used += len(x)
        return s["menu"]+page, out

    async def start(self, goal):
        self.mind = m = brain.Session(goal, lambda *_: None)
        s = await self.snap()
        m.controls, m.screen = self.screen(s)
        return m

    async def answer(self, name, extra, before):
        s = await self.snap()
        listing, text = self.screen(s, self.mind.controls)
        came, went = [t for t in text if t not in before], [t for t in before if t not in text]
        r = dict(visible_controls=listing, screen_text_now=text, text_changed=dict(appeared=came[:14], disappeared=went[:14]) if came or went else
                 ("page text unchanged, but new controls appeared (a menu or list opened): see the first entries of visible_controls" if s["menu"] else "no visible text changed"),
                 text_cursor=f"blinking in '{s['focus']}'" if s["focus"] else "not in any text field", **{"ok": True, **extra})
        keep = r.pop("visible_controls")
        old, self.mind.controls = self.mind.controls, keep
        self.mind.result(name, dict(r, visible_controls=", ".join(keep)) if not any(", " in c for c in keep) else self.direct(r, old, keep))
        self.mind.open = None

    def direct(self, r, old, keep):
        """Names with a comma would be cut in two by the list form; Nyx's 'same as before except' form keeps them whole."""
        self.mind.controls = old
        return dict(r, visible_controls=dict(same_as_before_except=dict(gone=old, new=keep)))

    async def act(self, got):
        """Does it, and tells his memory what happened. True when he says he is done."""
        name, args = got
        m = self.mind
        m.n += 1
        m.open = (name, "; ".join(map(brain._step, args["steps"])) if name == "act" else f"{name} {next(iter(args.values()), '')}"[:120])
        m.misses, m.notes = 0, []
        self.steps += 1
        before = list(m.screen)
        if name == "done":
            return True
        if name == "wait":
            await asyncio.sleep(min(2, args["seconds"]))
            await self.answer(name, dict(status="waited"), before)
        elif name == "find":
            hit = await self.now.run(f"NX.find({json.dumps(args['text'])})") if self.now.page else None
            await self.answer(name, dict(status="found", matches=hit["matches"], text_right_after_it=hit["after"]) if hit else
                              dict(ok=False, status="not_found", matches=[], hint="Nothing with those words in the window. It may be on another page, or still loading."), before)
        elif name == "open_app":
            await self.answer(name, dict(ok=False, status="refused", message="no such program on this PC; the task is in this window"), before)
        else:
            extra = {}
            for k, s in enumerate(args["steps"]):
                try:
                    r = await self.one(s)
                except (RuntimeError, asyncio.TimeoutError) as e:
                    self.errors.append(str(e)[:200])
                    r = dict(ok=False, why="the page did not react")
                if r.get("picked"):
                    extra["picked"] = r["picked"]
                if not r["ok"]:
                    extra = dict(ok=False, status="refused_before_input", reason=(f"the first {k} steps were done, then: " if k else "")+r["why"])
                    break
            await self.answer(name, extra, before)
        return False

    async def one(self, s):
        label, t = str(s.get("target_label") or ""), self.now
        op, keys = s.get("op"), str(s.get("keys") or "").lower().replace(" ", "")
        if op == "click":
            if label.startswith("Tab:"):
                hit = [i for i, x in enumerate(self.tabs) if x.title == label[4:] or brain_short(x.title) == label[4:]]
                if hit:
                    return await self.turn(hit[0])
            if label == "Btn:Back":
                if len(t.trail) > 1:
                    t.trail.pop()
                    await t.run(f"NX.turn({json.dumps(t.trail[-1])})")
                return dict(ok=True)
            if label == "Btn:New Tab":
                return await self.fresh()
            if label in ("Edit:Address and search bar", "Edit:Search Google or type a URL"):
                self.bar = ""
                return dict(ok=True)
        if op == "type" and getattr(self, "bar", None) is not None:
            self.bar = str(s.get("text") or "")
            return dict(ok=True)
        if op == "key" and keys == "enter" and getattr(self, "bar", None) is not None:
            want, self.bar = self.bar, None
            path = want.split("://")[-1]
            for i, x in enumerate(self.tabs):
                if x.page and path.split("#")[0].strip("/").lower() in (f"{self.domain}/{x.page}", *([self.domain, "www."+self.domain] if i == 0 else [])):
                    if i != self.front:
                        await self.turn(i)
                    await self.now.run(f"NX.turn({json.dumps(path.split('#')[1] if '#' in path else '')})")
                    return dict(ok=True)
            return dict(ok=False, why=f"{path[:60]} could not be opened: this computer has no internet. The site for this task is already open in a tab")
        if op == "click":
            self.bar = None
        if op == "key" and keys in ("ctrl+t", "ctrl+w", "ctrl+tab", "f5", "alt+left", "ctrl+r", "browserback"):
            if keys == "ctrl+t":
                return await self.fresh()
            if keys == "ctrl+w" and len(self.tabs) > 1:
                self.tabs.pop(self.front)
                return await self.turn(max(0, self.front-1))
            if keys == "ctrl+tab":
                return await self.turn((self.front+1) % len(self.tabs))
            if keys in ("alt+left", "browserback"):
                return await self.one(dict(op="click", target_label="Btn:Back"))
            return dict(ok=True)
        if t.page is None:
            return dict(ok=False, why="this tab is empty")
        if label in self.which:
            s = dict(s, n=self.which[label])
        return await t.run(f"NX.act({json.dumps(s)})")

    async def fresh(self):
        self.tabs.append(Tab(self.b, None, None, "New Tab", None))
        self.front, self.bar = len(self.tabs)-1, ""
        return dict(ok=True)

    async def turn(self, i):
        self.front, self.bar = i, None
        if self.now.page:
            await self.b.send("Target.activateTarget", targetId=self.now.target)
            await self.now.run("NX.front(); NX.wait(20)")
        return dict(ok=True)

    async def judge(self, i, answer):
        t = next(x for x in self.tabs if x.page)
        return await t.run(f"(()=>{{NX.left(); const [a, s] = NX.solve({i}), b = localStorage.getItem('before'); return [NX.judge({i}, {json.dumps(answer)}), a, s == b, localStorage.getItem('S') == b]}})()")

    async def exam(self):
        return await self.tabs[0].run("NX.exam()")


def brain_short(s):
    return s if len(s) <= 32 else s[:19].rstrip()+"…"+s[-12:].lstrip()


async def look(apps, name, seed=1, noise=""):
    async with Browser(apps, 8911) as b:
        r = await Run(b, name, seed, noise).open()
        x = await r.exam()
        print(json.dumps(x, indent=0, ensure_ascii=True)[:3500])
        m = await r.start(x["tasks"][0]["say"][0] if x.get("tasks") else "Look around")
        print(ascii(m.prompt()[-1]["content"]).replace("\\n", "\n")[:3500], r.errors)

if __name__ == "__main__":
    asyncio.run(look(sys.argv[1], sys.argv[2], *(int(a) for a in sys.argv[3:4]), *sys.argv[4:5]))
