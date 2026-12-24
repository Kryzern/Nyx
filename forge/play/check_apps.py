"""Opens every site with a few seeds, tests its tasks and checks, and has DeepSeek repair what is broken.
python check_apps.py APPS [ROUNDS] [ONLY-MOD REST]  -> APPS/good.json {app: {task index: [seeds it is sound for]}}"""
import asyncio, collections, json, pathlib, sys, time
import aiohttp
from env import Browser, Run
from gen_apps import code, say, SPENT

SEEDS = (1, 2, 3)


async def test(b, name, gate):
    """-> (sound tasks, what is wrong as text for the writer)"""
    sound, wrong, pages = collections.defaultdict(list), [], [0]
    async with gate:
        for seed in SEEDS:
            r = Run(b, name, seed)
            try:
                await asyncio.wait_for(r.open(), 25)
                s = await r.snap()
                if len(s["names"]) < 3 or r.errors:
                    wrong.append(f"seed {seed}: the first page shows {len(s['names'])} controls; errors: {r.errors[:3]}")
                if len(r.tabs) > 1:
                    one = await r.now.run("$('#app').innerText")
                    await r.turn(1)
                    if one == await r.now.run("$('#app').innerText"):
                        wrong.append(f"seed {seed}: DEAD MENU: both browser tabs show the same page. draw(page, path, q) must draw a different site for each name in APP.tabs: check `page` first, then path")
                    await r.turn(0)
                for i in range(len(r.tabs)):
                    await r.turn(i)
                    n, bad = await r.now.run("NX.crawl()")
                    pages[0] += n
                    if bad:
                        wrong.append(f"seed {seed}: BROKEN PAGES in tab {r.now.page!r}: "+"; ".join(bad[:6])+". draw(page, path, q): `page` is always the fixed tab name, path[0] is the place from href='#place'; r exists only in world and tasks")
                await r.turn(0)
                x = await r.exam()
                if x.get("broken"):
                    wrong.append(f"seed {seed}: {x['broken']}")
                for i, t in enumerate(x.get("tasks") or []):
                    says = t.get("say") or []
                    bad = (t.get("error") and "throws "+t["error"]) or (t.get("idle") and "check accepts the untouched start state with the answer 'Done.'") or (
                        not t.get("good") and f"check rejects the result of solve (answer {str(t.get('answer'))[:60]!r})") or (
                        (len(says) < 2 or not all(isinstance(w, str) and "undefined" not in w and "NaN" not in w and "[object" not in w for w in says)) and f"bad wording {str(says)[:120]}")
                    if bad:
                        wrong.append(f"seed {seed}, task {i} ({str(says[0])[:80] if says else ''}): {bad}")
                    else:
                        sound[i].append(seed)
                # Every place in the menu must open without an error
                same, tried, was = 0, 0, await r.now.run("[location.hash, $('#app').innerText]")
                for link in [n for n in s["names"] if n.startswith("Link:")][:8]:
                    await r.now.run(f"NX.act({json.dumps(dict(op='click', target_label=link))})")
                    now = await r.now.run("[location.hash, $('#app').innerText]")
                    if now[0] != was[0]:
                        tried, same = tried+1, same+(now[1] == was[1])
                    was = now
                    await r.snap()
                if tried >= 2 and same >= tried*.5:
                    wrong.append(f"seed {seed}: DEAD MENU: {same} of {tried} links in the menu do not change the page. draw(page, path, q): `page` is always the fixed tab name; use path[0] "
                                 "(from href='#place') to decide what to show, everywhere in the file")
                if r.errors:
                    wrong.append(f"seed {seed}: errors while opening the menu links: {list(dict.fromkeys(r.errors))[:3]}")
            except Exception as e:
                wrong.append(f"seed {seed}: {str(e)[:300] or type(e).__name__}")
            finally:
                await r.close()
    return {i: s for i, s in sound.items() if len(s) >= 2}, list(dict.fromkeys(wrong))


async def fix(http, f, wrong, spec, gate):
    async with gate:
        text = f.read_text("utf8")
        said = await say(http, [{"role": "system", "content": spec}, {"role": "user", "content": "This file has problems:\n- "+"\n- ".join(wrong[:12])+"\n\nReturn the whole corrected file, only code."
                                "\n\n"+text}], "none", 32000, .3)
        new = code(said)
        if len(new) > 6000 and "APP" in new:
            f.write_text(new, "utf8")


async def main():
    apps, rounds = pathlib.Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 2
    spec = (pathlib.Path(__file__).parent/"SPEC.md").read_text("utf8")
    known = json.loads((apps/"good.json").read_text()) if (apps/"good.json").exists() else {}
    todo, wrong = [f for f in sorted(apps.glob("a*.js")) if (f.stem not in known or "all" in sys.argv or "two" in sys.argv and int(f.stem[1:]) % 4 == 3) and f.stat().st_size], {}
    async with Browser(apps, 8912) as b, aiohttp.ClientSession() as http:
        for k in range(rounds+1):
            t, gate = time.time(), asyncio.Semaphore(16)
            got = await asyncio.gather(*(test(b, f.stem, gate) for f in todo))
            again = []
            for f, (sound, bad) in zip(todo, got):
                if len(sound) >= len((known.get(f.stem) or {})):
                    known[f.stem] = sound
                if len(sound) < 8 or any("errors while" in w or "first page" in w or "DEAD MENU" in w or "BROKEN PAGES" in w for w in bad):
                    again.append(f)
                    wrong[f.stem] = bad
            (apps/"good.json").write_text(json.dumps(known))
            print(f"round {k}: {len(todo)} sites in {time.time()-t:.0f} s, {len(again)} need repair; {sum(len(v) for v in known.values())} sound tasks on {sum(len(v) >= 4 for v in known.values())} sites  ${SPENT[0]:.2f}", flush=True)
            if k == rounds or not again:
                break
            g2 = asyncio.Semaphore(16)
            await asyncio.gather(*(fix(http, f, wrong[f.stem], spec, g2) for f in again), return_exceptions=True)
            for f in again:
                known.pop(f.stem, None)
            todo = again
    (apps/"wrong.json").write_text(json.dumps(wrong, indent=1))

if __name__ == "__main__":
    asyncio.run(main())
