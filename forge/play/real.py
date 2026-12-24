"""One task on a WebHarbor site: a real web server with real pages. Read and clicked like the practice sites (kit.js, in a
world of its own so that it never meets the site's own scripts)."""
import asyncio, base64, json, time
from urllib.parse import urlsplit
from env import HERE, Run, Tab
import wh

KIT = (HERE/"kit.js").read_text("utf8")+"\n;globalThis.NX = NX;"
QUIET = """new Promise(done => { let t; const end = () => { m.disconnect(); done(1); }, again = () => { clearTimeout(t); t = setTimeout(end, 90); }, m = new MutationObserver(again);
m.observe(document, {subtree: true, childList: true, attributes: true, characterData: true}); again(); setTimeout(end, 1200); })"""
PAGE = "window.confirm = () => true; window.alert = () => {}; window.prompt = (a, b) => b ?? ''; window.open = u => { if (u) location.href = u; return null; };"


class RealTab(Tab):
    def __init__(self, b, target, session):
        super().__init__(b, target, session, "", "x")
        self.ctx, self.loading, self.url = None, False, ""
        b.told[session] = self.event

    def event(self, what, p):
        if p.get("frameId", self.target) != self.target and (p.get("frame") or {}).get("id") != self.target:
            return
        if what in ("Page.frameStartedLoading", "Page.frameRequestedNavigation", "Page.frameScheduledNavigation"):
            self.loading = True
        elif what == "Page.frameStoppedLoading":
            self.loading = False
        elif what == "Page.frameNavigated" and p["frame"]["id"] == self.target:
            self.ctx = None

    async def world(self):
        if self.ctx is None:
            for k in range(60):
                try:
                    c = (await self.b.send("Page.createIsolatedWorld", self.session, frameId=self.target, worldName="nx"))["executionContextId"]
                    d = await self.b.send("Runtime.evaluate", self.session, contextId=c, returnByValue=True, expression="document.body ? typeof NX : 'early'")
                    if d["result"].get("value") == "early":
                        await asyncio.sleep(.05)
                        continue
                    if d["result"].get("value") != "object":
                        await self.b.send("Runtime.evaluate", self.session, contextId=c, expression=KIT)
                    self.ctx = c
                    break
                except RuntimeError:                        # the page changed under our feet
                    await asyncio.sleep(.05)
            else:
                raise RuntimeError("page did not load")
        return self.ctx

    async def run(self, code, wait=True, once=False):
        for k in range(8):
            c = await self.world()
            try:
                d = await self.b.send("Runtime.evaluate", self.session, contextId=c, expression=code, awaitPromise=wait, returnByValue=True, userGesture=True)
            except RuntimeError as e:
                self.ctx = None
                if "Cannot find context" not in str(e) and once:
                    return None                             # it ran, and the page went away because of it
                await asyncio.sleep(.05)
                continue
            if "exceptionDetails" in d:
                e = d["exceptionDetails"]
                raise RuntimeError("page: "+str((e.get("exception") or {}).get("description") or e.get("text"))[:400])
            return d["result"].get("value")
        raise RuntimeError("the page keeps changing")

    async def settle(self, first=.06):
        await asyncio.sleep(first)
        for _ in range(3):
            end = time.time()+10
            while self.loading and time.time() < end:
                await asyncio.sleep(.03)
            await self.run(QUIET)
            if not self.loading:
                break
        self.url = await self.run("location.href")


class Real(Run):
    def __init__(self, b, app, seed, noise="", size=None, new_first=True):
        super().__init__(b, app, seed, noise, size, new_first)
        self.site, self.path, self.shots = app.split(":")[1], [], []

    async def open(self):
        self.copy = await asyncio.to_thread(wh.Copy, self.site)
        await asyncio.to_thread(self.copy.start)
        self.context = (await self.b.send("Target.createBrowserContext"))["browserContextId"]
        self.domain = urlsplit(wh.wishes(self.site)[0]["upstream_url"]).netloc or self.site
        self.tabs = [await self.load(self.copy.home)]
        await self.shoot(self.tabs[0])
        self.seen = await self.words(self.tabs[0])
        return self

    async def load(self, url):
        t = (await self.b.send("Target.createTarget", url="about:blank", browserContextId=self.context))["targetId"]
        s = (await self.b.send("Target.attachToTarget", targetId=t, flatten=True))["sessionId"]
        tab = RealTab(self.b, t, s)
        await self.b.send("Page.enable", s)
        await self.b.send("Page.addScriptToEvaluateOnNewDocument", s, source=PAGE)
        await self.b.send("Emulation.setDeviceMetricsOverride", s, width=self.size[0], height=self.size[1], deviceScaleFactor=1, mobile=False)
        await self.b.send("Emulation.setFocusEmulationEnabled", s, enabled=True)
        tab.loading = True
        await self.b.send("Page.navigate", s, url=url)
        await tab.settle()
        return tab

    async def close(self):
        for t in self.tabs:
            self.b.told.pop(t.session, None)
        await super().close() if hasattr(self, "context") else None
        if hasattr(self, "copy"):
            await asyncio.to_thread(self.copy.remove)

    async def wish(self, k):
        return [wh.wish(self.site, k)["ques"]]

    def where(self, t, s):
        return self.domain+s["hash"] if t.page else ""

    async def snap(self):
        t = self.now
        if t.page:
            u = urlsplit(t.url)
            t.title = (await t.run("document.title"))[:80] or self.site
        s = await super().snap()
        if t.page:
            s["hash"] = (u.path if u.path != "/" else "/")+("?"+u.query if u.query else "")+("#"+u.fragment if u.fragment else "")
            if s["hash"] != t.trail[-1]:
                t.trail.append(s["hash"])
        return s

    async def shoot(self, t):
        """The checks want to see pictures of the run."""
        for _ in range(3):
            try:
                y = await t.run("[scrollX, scrollY]")
                d = await self.b.send("Page.captureScreenshot", t.session, 8, format="png", optimizeForSpeed=True, clip=dict(x=y[0], y=y[1], width=self.size[0], height=self.size[1], scale=1000/self.size[0]))
                return self.shots.append(base64.b64decode(d["data"]))
            except (RuntimeError, asyncio.TimeoutError):
                await asyncio.sleep(.1)
        self.shots.append(self.shots[-1])

    async def noted(self, t, what, before, text=""):
        """A step as the checks know it: the page it was done on with its text, what was done, and where that led."""
        await self.shoot(t)
        self.path.append((before, dict(key="press").get(what, what), text, t.url, self.seen))
        self.seen = await self.words(t)

    async def words(self, t):
        return (await t.run("document.title+'\\n'+document.body.innerText"))[:20000]

    async def touch(self, t, s):
        before = t.url
        r = await t.run(f"NX.act({json.dumps(s)}).then(r => ({{...r, at: NX.at}}))", once=True) or dict(ok=True)
        if r["ok"]:
            await t.settle()
            await self.noted(t, s["op"], before, str(s.get("text") or s.get("keys") or ""))
        return r

    async def back(self):
        t = self.now
        h = await self.b.send("Page.getNavigationHistory", t.session)
        if h["currentIndex"] > 1:                           # 0 is the blank page it was opened with
            before, t.loading = t.url, True
            await self.b.send("Page.navigateToHistoryEntry", t.session, entryId=h["entries"][h["currentIndex"]-1]["id"])
            await asyncio.sleep(.1)
            t.loading = False                               # a page from the memory may not say that it has loaded
            await t.settle()
            await self.noted(t, "go_back", before)
        return dict(ok=True)

    async def visit(self, want):
        host, _, rest = want.strip().split("://")[-1].partition("/")
        bare = lambda x: x.lower().removeprefix("www.")
        if bare(host) not in (bare(self.domain), f"localhost:{self.copy.port}"):
            return dict(ok=False, why=f"{want[:60]} could not be opened: this computer has no internet. The site for this task is already open in a tab")
        t, url = self.now, self.copy.home+rest
        if t.page is None:
            self.tabs[self.front] = t = await self.load(url)
            await self.noted(t, "navigate", self.copy.home)
        else:
            before, t.loading = t.url, True
            await self.b.send("Page.navigate", t.session, url=url)
            await t.settle()
            await self.noted(t, "navigate", before)
        return dict(ok=True)

    async def judge(self, i, answer):
        if not self.path:
            t = self.tabs[0]
            await self.noted(t, "look", t.url)
        jar = (await self.b.send("Network.getCookies", self.now.session, urls=[self.copy.home]))["cookies"] if self.now.page is not None else []
        good, why = await asyncio.to_thread(self.copy.grade, i, self.path, answer, self.shots, self.seen, jar)
        return good, why, False, False

