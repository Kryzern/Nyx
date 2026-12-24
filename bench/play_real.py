"""Practice sites (forge/play) through the real Nyx: a real Chrome window with a clean profile, real clicks and keys.
python bench/play_real.py APPS --label NAME [--n 20] [--part held|train] [--env K=V]"""
import argparse, http.server, json, os, random, statistics, sys, threading, time, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"bench"), str(ROOT/"nyx"), str(ROOT)]
OUT = Path("D:/nyx_data/play_real")
KIT = ROOT/"forge/play/kit.js"
PAGE = """<!DOCTYPE html><html lang=en><head><meta charset=utf-8><title>.</title><style>body{font:15px system-ui;margin:0}#toast{position:fixed;right:20px;bottom:20px;background:#333;color:#fff;padding:10px}</style>
<script src=/kit.js></script><script>addEventListener('error',e=>NX.errors.push(String(e.message)))</script><script src="/app/%s.js"></script></head><body><div id=app></div></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("apps")
    ap.add_argument("--label", default="run")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--part", default="train")
    ap.add_argument("--env", action="append", default=[])
    a = ap.parse_args()
    for kv in a.env:
        k, _, v = kv.partition("=")
        os.environ[k] = v
    for k, v in dict(SLIP_SECOND_MONITOR="1", SLIP_BRAIN="nyx-1", SLIP_NYX1="1", SLIP_NYX1_PLAN="1", SLIP_ROW_NAMES="1").items():
        os.environ.setdefault(k, v)
    apps = Path(a.apps)

    class Site(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.split("?")[0].strip("/").split("/")
            js = path[-1].endswith(".js")
            body = KIT.read_bytes() if path == ["kit.js"] else (apps/Path(path[1]).name).read_bytes() if path[0] == "app" else (PAGE % Path(path[0]).name).encode() if len(path) == 2 else None
            self.send_response(200 if body else 404)
            self.send_header("Content-Type", ("text/javascript" if js else "text/html")+"; charset=utf-8")
            self.end_headers()
            self.wfile.write(body or b"")

        def log_message(self, *_):
            pass
    threading.Thread(target=http.server.ThreadingHTTPServer(("127.0.0.1", 8821), Site).serve_forever, daemon=True).start()
    import v2_suite as S
    from websockets.sync.client import connect
    good = json.loads((apps/"good.json").read_text())
    held = lambda x: int(x[1:]) % 10 == 7
    rng = random.Random(f"real{a.part}")
    names = sorted(x for x in good if good[x] and held(x) == (a.part == "held"))
    rng.shuffle(names)
    todo = [(x, int(rng.choice(list(good[x]))), rng.randrange(10, 100000), rng.choice(["", "", "f", "h", "c", "p", "fa"])) for x in names[:a.n]]
    tabs = lambda: [x for x in json.loads(urllib.request.urlopen("http://127.0.0.1:8822/json", timeout=3).read()) if x["type"] == "page"]

    def js(tab, code):
        with connect(tab["webSocketDebuggerUrl"], max_size=None) as ws:
            ws.send(json.dumps(dict(id=1, method="Runtime.evaluate", params=dict(expression=code, awaitPromise=True, returnByValue=True))))
            while (d := json.loads(ws.recv(timeout=15))).get("id") != 1:
                pass
        if "exceptionDetails" in d["result"]:
            raise RuntimeError(str(d["result"]["exceptionDetails"])[:300])
        return d["result"]["result"].get("value")

    OUT.mkdir(parents=True, exist_ok=True)
    rect, rows = S.main_rect(), []
    for app, i, seed, noise in todo:
        url = lambda p: f"http://{app}.localhost:8821/{app}/{p}?seed={seed}&noise={noise}"
        c = type("Play", (S.ChromeTask,), dict(url=url("_"), flags=("--remote-debugging-port=8822",)))()
        run, ok, goal, wanted = dict(status="harness_error", answer="", log=[], calls=0, wall_s=0), False, "", ""
        try:
            c.setup(rect)
            first = next(x for x in tabs() if ".localhost" in x["url"])
            time.sleep(.3)
            pages = js(first, "APP.tabs")
            for t in pages[1:]:
                urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8822/json/new?"+urllib.parse.quote(url(t["page"]), safe=":/?=&"), method="PUT"), timeout=5).read()
            time.sleep(.5 if pages[1:] else 0)
            where = {pages[0]["page"]: first} | {t["page"]: next(x for x in tabs() if f"/{app}/{t['page']}?" in x["url"]) for t in pages[1:]}
            for t in pages:
                js(where[t["page"]], f"document.title={json.dumps(t['title'])}; NX.boot({json.dumps(t['page'])})")
            urllib.request.urlopen(f"http://127.0.0.1:8822/json/activate/{first['id']}", timeout=3).read()
            time.sleep(.6)
            goal = random.Random(seed).choice(js(first, f"NX.tasks()[0][{i}].say"))
            run = S.run_stream(goal, c.hwnd, rect, max_steps=30, timeout=120, confirm="auto")
            time.sleep(.3)
            ok, wanted = js(first, f"(()=>{{NX.left(); const [x, s] = NX.solve({i}); return [NX.judge({i}, {json.dumps(run['answer'] or '')}), x]}})()")
        except Exception as e:
            run["log"] = list(run["log"])+[repr(e)]
            run["status"] += " "+repr(e)[:120]
        finally:
            try:
                c.teardown()
            except Exception:
                pass
        rows.append(dict(app=app, task=i, seed=seed, noise=noise, ok=bool(ok), goal=goal, reference=wanted, answer=run["answer"], calls=run["calls"], wall_s=run["wall_s"], status=run["status"], log=run["log"]))
        with open(OUT/f"{a.label}.jsonl", "a", encoding="utf8") as f:
            f.write(json.dumps(rows[-1])+"\n")
        print(f"{'PASS' if ok else 'FAIL'} {app} {i} {run['wall_s']:5.1f} s calls {run['calls']:>2} {run['status'][:60]:10} {ascii(goal[:90])} -> {ascii((run['answer'] or '')[:90])}", flush=True)
    fair = [r for r in rows if not r["status"].startswith(("harness", "halted"))]
    per = [r["wall_s"]/max(1, r["calls"]) for r in fair]
    print(f"ALL {a.label} {sum(r['ok'] for r in fair)} of {len(fair)}, {statistics.median(per or [0]):.2f} s a call", flush=True)


if __name__ == "__main__":
    import urllib.parse
    main()
