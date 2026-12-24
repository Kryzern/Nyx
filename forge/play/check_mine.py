"""Checks practice sites in one folder, without repairing anything. python check_mine.py FOLDER PORT [a400 a401 ...]
Per site: does every page open, are the tasks sound for 4 seeds, does a check also accept the result of another task, how long are the
tasks' wordings. Writes FOLDER/good.json. Exit code 0 when all named sites are fine."""
import asyncio, json, pathlib, sys
import check_apps
from env import Browser, Run

check_apps.SEEDS = (1, 2, 3, 4)


async def cross(b, name, gate):
    """The end state of one task must not satisfy another one's check."""
    out = []
    async with gate:
        r = Run(b, name, 5)
        try:
            await asyncio.wait_for(r.open(), 25)
            n = await r.now.run("NX.tasks()[0].length")
            done = [await r.now.run(f"NX.solve({i})") for i in range(n)]
            for i in range(n):
                for j in range(n):
                    if i != j and await r.now.run(f"NX.judge({i},{json.dumps(done[j][0])},{json.dumps(done[j][1])})"):
                        out.append(f"the check of task {i} also accepts the end state of task {j}")
            if n < 12:
                out.append(f"only {n} tasks, 12 wanted")
            if len(r.tabs) < 2:
                out.append("only one tab")
        except Exception as e:
            out.append(f"seed 5: {str(e)[:300] or type(e).__name__}")
        finally:
            await r.close()
    return out


async def main():
    apps, port = pathlib.Path(sys.argv[1]), int(sys.argv[2])
    names = sys.argv[3:] or sorted(f.stem for f in apps.glob("a*.js"))
    known = json.loads((apps/"good.json").read_text()) if (apps/"good.json").exists() else {}
    gate, bad = asyncio.Semaphore(3), 0
    async with Browser(apps, port) as b:
        for a, (sound, wrong), more in zip(names, await asyncio.gather(*(check_apps.test(b, a, gate) for a in names)), await asyncio.gather(*(cross(b, a, gate) for a in names))):
            known[a] = {i: s for i, s in sound.items() if len(s) == 4}
            bad += bool(wrong or more)
            print(f"{a}: {len(known[a])} sound tasks", "| FINE" if not wrong + more else "")
            for w in (wrong+more)[:14]:
                print("   -", w)
    (apps/"good.json").write_text(json.dumps(known))
    sys.exit(bool(bad))

if __name__ == "__main__":
    asyncio.run(main())
