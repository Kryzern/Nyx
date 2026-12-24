"""DeepSeek behind nyx-1's door, to test the real Nyx with his reading and commands while the graphics card is busy.
Practice sites only: what the window shows goes to Fireworks. python stand_in.py [PORT]; then SLIP_NYX1_URL=http://127.0.0.1:PORT"""
import json, sys
import aiohttp
from aiohttp import web
from gen_apps import SPENT, say
from teach import TEACHER


async def answer(r):
    b = json.loads(await r.read())
    text = await say(r.app["http"], [{"role": "system", "content": TEACHER}, b["messages"][-1]], "low", 3000, float(b.get("heat", 0)))
    print(f"${SPENT[0]:.2f}", flush=True)
    return web.Response(text=text)


async def http(app):
    async with aiohttp.ClientSession() as app["http"]:
        yield

if __name__ == "__main__":
    app = web.Application(client_max_size=2**26)
    app.cleanup_ctx.append(http)
    app.router.add_post("/say", answer)
    app.router.add_get("/health", lambda r: web.json_response(dict(ready=True, gb=0)))
    web.run_app(app, host="127.0.0.1", port=int(sys.argv[1]) if len(sys.argv) > 1 else 8797, access_log=None, print=None)
