"""nyx-1 himself does practice tasks (his server must run). python student.py APPS OUT.jsonl N held|train [AT_ONCE]
SLIP_NYX1_PLAN=0: as he is today, with rules and examples to read. =1: as he is taught.
part "mix": he starts, and DeepSeek takes over from where he gets stuck, wants to stop, or after a few steps by chance. What
DeepSeek writes from there, in a run that passes, is how to get out of his own mistakes. "own": training sites, a little daring."""
import asyncio, json, os, pathlib, random, sys, time
os.environ.setdefault("SLIP_NYX1_PLAN", "1")
import aiohttp
from env import Browser, brain
from gen_apps import SPENT
from teach import NOISE, bundles, pairs, play, teacher

HELD = lambda a: int(a[1:]) % 10 == 7                       # sites he never sees in training


async def main():
    apps, out, n, part = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    wide, rng, t0, done, think = int(sys.argv[5]) if len(sys.argv) > 5 else 4, random.Random(f"{part}{n}"), time.time(), [], []
    gate, turn = asyncio.Semaphore(wide), asyncio.Lock()
    todo = [tuple(p) for p in json.loads(pathlib.Path(part).read_text())[:n]] if part.endswith(".json") else [(*p, rng.choice(NOISE)) for p in (bundles if "many" in out.stem else pairs)(apps, n, rng, HELD if part == "held" else lambda a: not HELD(a))]
    async with Browser(apps, 8915) as b, aiohttp.ClientSession() as http:
        help_him = teacher(http, "low")

        async def ask(m, prompt):
            if part != "mix":
                return await his(m, prompt)
            if not hasattr(m, "until"):
                m.until, m.by, m.count = random.Random(prompt[-1]["content"]).choice([1, 2, 3, 4, 5, 7, 9, 12]), "him", 0
            if m.by == "him" and (m.count >= m.until or m.misses or getattr(m, "stuck", False)):
                m.by = "teacher"
            if m.by == "him":
                m.count += 1
                text = await his(m, prompt)
                got = brain.parse_short(text, m.listed)
                if got and got[0] != "done":
                    return text
                m.by = "teacher"
            return await help_him(m, prompt)

        async def his(m, prompt):
            m.his = True
            async with turn:
                t = time.perf_counter()
                async with http.post("http://127.0.0.1:8799/say", json=dict(messages=prompt, most=200, heat=.5 if m.misses else .4 if part == "own" else 0.)) as r:
                    text = await r.text()
                think.append(time.perf_counter()-t)
                return text

        async def one(a, i, seed, noise):
            async with gate:
                row = await play(b, http, a, i, seed, noise, random.Random(seed), ask, most=26 if part == "mix" or isinstance(i, list) else 16)
                if row["why"].startswith("broke"):          # the browser stumbled, not he: once more
                    row = await play(b, http, a, i, seed, noise, random.Random(seed), ask, most=26 if part == "mix" or isinstance(i, list) else 16)
            done.append(row)
            with open(out, "a", encoding="utf8") as f:
                f.write(json.dumps(row)+"\n")
        await asyncio.gather(*(one(*p) for p in todo))
    fair = [r for r in done if not r["why"].startswith("broke")]
    think.sort()
    print(f"{out.stem} {part}: {sum(r['ok'] for r in fair)} of {len(fair)} passed, thinking {1000*think[len(think)//2]:.0f} ms a step, {time.time()-t0:.0f} s, ${SPENT[0]:.2f}")

if __name__ == "__main__":
    asyncio.run(main())
