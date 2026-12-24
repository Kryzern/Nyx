"""The practice wall: every running practice browser as a small live screen, with Nyx's cursor drawn over it.
python wall.py [PORT]   then open http://127.0.0.1:8960
Practice programs report to it with Reporter below. Pictures are only taken while somebody has the page open."""
import asyncio, base64, collections, json, pathlib, sys, time
import aiohttp
from aiohttp import web

PORT, HERE = 8960, pathlib.Path(__file__).parent


class Reporter:
    """Used by the practice programs. Never slows or breaks a run: when the wall is off, it stays quiet for a while and asks again."""
    def __init__(self, who):
        self.who, self.http, self.watched, self.big, self.next = who, None, False, "", 0

    async def tell(self, **what):
        now = time.monotonic()
        if now < self.next:
            return
        try:
            self.http = self.http or aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=2))
            async with self.http.post(f"http://127.0.0.1:{PORT}/tell", json=dict(what, who=self.who)) as r:
                d = await r.json()
                self.watched, self.big = d["watched"], d["big"]
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, KeyError, OSError):
            self.watched, self.next = False, now+10

    async def close(self):
        if self.http:
            await self.http.close()


class Wall:
    def __init__(self):
        self.runs, self.slots, self.eyes, self.big, self.pics = {}, {}, set(), "", {}
        self.ends, self.count, self.begun = collections.deque(maxlen=4000), collections.Counter(), time.time()

    def totals(self):
        now = time.time()
        late = [t for t, _ in self.ends if now-t < 600]
        span = max(30, min(600, now-(late[0] if late else now)))
        return dict(kind="totals", who=collections.Counter(r["who"] for r in self.runs.values() if not r.get("over")), tries=self.count["tries"], passed=self.count["passed"], playing=sum(not r.get("over") for r in self.runs.values()),
                    hour=round(3600*len(late)/span) if len(late) > 2 else None, recent=[ok for _, ok in list(self.ends)[-100:]])

    async def send(self, what):
        for w in list(self.eyes):
            try:
                await asyncio.wait_for(w.send_json(what), 2)
            except (ConnectionError, asyncio.TimeoutError, RuntimeError):
                self.eyes.discard(w)

    async def tell(self, r):
        d = await r.json()
        i, kind = str(d["run"]), d["kind"]
        pic = d.pop("pic", None)
        if kind == "start":
            now = time.time()
            for k in [k for k, v in self.runs.items() if now-v["at"] > 240 and not v.get("over")]:      # its program was stopped
                self.runs[k]["over"] = now
            taken = {v["slot"] for v in self.runs.values() if not v.get("over")}
            d["slot"] = min((s for s in range(len(taken)+1) if s not in taken))
            for k in [k for k, v in self.runs.items() if v["slot"] == d["slot"]]:
                self.runs.pop(k); self.pics.pop(k, None)
            self.runs[i] = dict(d, at=now, log=[])
        elif i in self.runs:
            run = self.runs[i]
            run["at"] = time.time()
            if kind == "step":
                run["log"] = (run["log"]+[dict(n=d["n"], did=d["did"], note=d["note"], came=d["came"])])[-60:]
                run.update(n=d["n"], tabs=d["tabs"], front=d["front"], address=d["address"], shape=d["shape"])
            if kind == "end":
                run.update(over=time.time(), ok=d["ok"], why=d["why"])
                self.count["tries"] += 1
                self.count["passed"] += bool(d["ok"])
                self.ends.append((time.time(), bool(d["ok"])))
        else:
            return web.json_response(dict(watched=bool(self.eyes), big=self.big))
        if pic:
            self.pics[i] = base64.b64decode(pic)
            d["pic"] = f"/pic/{i}?{d.get('n', 0)}-{len(pic)}"
            self.runs[i]["pic"] = d["pic"]
        d["slot"] = self.runs[i]["slot"]
        await self.send(d)
        if kind != "step":
            await self.send(self.totals())
        return web.json_response(dict(watched=bool(self.eyes), big=self.big))

    async def eye(self, r):
        w = web.WebSocketResponse(heartbeat=20)
        await w.prepare(r)
        await w.send_json(dict(kind="all", runs=list(self.runs.values())))
        await w.send_json(self.totals())
        self.eyes.add(w)
        try:
            async for m in w:
                if m.type == aiohttp.WSMsgType.TEXT:
                    self.big = str(json.loads(m.data).get("big") or "")[:80]
        finally:
            self.eyes.discard(w)
            if not self.eyes:
                self.big = ""
        return w

    async def pic(self, r):
        p = self.pics.get(r.match_info["i"])
        return web.Response(body=p, content_type="image/jpeg", headers={"Cache-Control": "max-age=60"}) if p else web.Response(status=404)


@web.middleware
async def local(r, handler):
    """Only this PC, and no other web page."""
    ok = (f"127.0.0.1:{r.app['port']}", f"localhost:{r.app['port']}")
    if r.host not in ok or (r.headers.get("Origin") or f"http://{ok[0]}").split("://")[-1] not in ok:
        return web.Response(status=403)
    return await handler(r)


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else PORT
    app, wall = web.Application(middlewares=[local], client_max_size=8_000_000), Wall()
    app["port"] = port
    app.router.add_post("/tell", wall.tell)
    app.router.add_get("/eye", wall.eye)
    app.router.add_get("/pic/{i}", wall.pic)
    app.router.add_get("/", lambda r: web.Response(text=(HERE/"wall.html").read_text("utf8"), content_type="text/html", headers={"Cache-Control": "no-store"}))
    print(f"wall on http://127.0.0.1:{port}", flush=True)
    web.run_app(app, host="127.0.0.1", port=port, print=None, access_log=None)

if __name__ == "__main__":
    main()
