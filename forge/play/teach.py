"""DeepSeek does the practice tasks with nyx-1's commands and reads what nyx-1 reads. Runs that pass their check are kept.
python teach.py APPS OUT.jsonl N [AT_ONCE] [effort]"""
import asyncio, json, os, pathlib, random, re, sys, time
os.environ.setdefault("SLIP_NYX1_PLAN", "1")
import aiohttp
from env import Browser, Run, brain
from real import Real, wh
from gen_apps import say, SPENT

TEACHER = """You operate a browser window for the user. Each turn you get the request, what was done, your notes, and the screen as text with numbered CONTROLS.
Answer only with commands, one per line, nothing else:
c<number>  click that control. c<number> "<text>"  fill a field (this replaces what is in it) or choose that option in a dropdown (Cmb). c<number> ""  empties a field.
k <keys>  press keys, e.g. k enter, k esc. s down / s up  scroll. find "<words>"  search the whole page, also what is scrolled away. wait <seconds>  only while a page is loading.
done "<answer>"  when every part is finished or the question can be answered.
# <note>  a first line, at most 45 words, with facts and working. Write it whenever you count, compare, choose the highest or cheapest, calculate, check a condition,
or must carry something to another page or tab: name every item with its number, then the result. On a list with several pages note each page before you go on.
Examples: # paid: Ana, Ben, Lin, Omar = 4    # page 1 of 3: cheapest in stock Moss Jacket $27 (Oat Vest $19 is sold out)    # Table 5 minimum $60, plus 100 = 160
    # 85 guests, over 80: so 32A    # done: watched, cart; left: display name
For plain clicking and filling write no note, and never describe what you are doing.
Rules:
- Be quick: send every step you already know in one answer (fill several fields and press the button together). A click that opens a new page, tab or dialog comes last, because the numbers change after it.
- Take the shortest way: search, filter or sort instead of paging through. Do not visit pages you do not need.
- The numbers change on every screen: look each one up in CONTROLS now.
- Compare the REQUEST with DONE SO FAR part by part. Never repeat what worked. If a step changed nothing, do something else.
- Do exactly what was asked, nothing more. If it was already so, change nothing and say so. When the user changes their mind in the sentence, only the last wish counts.
- Changes that need Save, Apply or a confirmation are only done after that button. Confirm dialogs that belong to what was asked.
- Close cookie, newsletter and other pop-ups only if they are in the way, with the button that refuses. Never touch ads.
- For questions about all items (how many, the highest, the cheapest) make sure you have seen all of them, every page of the list, or a filter or sort that proves it.
- The answer in done is one short friendly sentence with the exact names and numbers from the page. For actions say what was done.
- As soon as everything is done, call done. Do not check again what the screen already shows."""

NOISE = ["", "", "", "f", "h", "fa", "c", "m", "fc", "hf", "p", "s", "hfa", "fp", "sf", "ac", "hm", "fcs"]


def clean(got, listed, text):
    """His commands written the one right way, from what will really be done."""
    name, args = got
    note = brain.noted(text)
    out = [f"# {note}"] if note else []
    if name == "done":
        return "\n".join(out+[f'done "{args["summary"]}"'])
    if name in ("find", "open_app"):
        return "\n".join(out+[f'{"find" if name == "find" else "app"} "{next(iter(args.values()))}"'])
    if name == "wait":
        return "\n".join(out+[f"wait {int(args['seconds'])}"])
    steps, i = args["steps"], 0
    while i < len(steps):
        s = steps[i]
        if s["op"] in ("click", "double", "right"):
            if s["target_label"] not in listed:
                return None
            line = {"click": "c", "double": "d", "right": "r"}[s["op"]]+str(listed.index(s["target_label"])+1)
            after = steps[i+1] if i+1 < len(steps) else {}
            if s["op"] == "click" and s["target_label"].startswith("Edit:") and [x.get("keys") for x in steps[i+1:i+3]] == ["ctrl+a", "backspace"]:
                line, i = f'{line} ""', i+2
            elif s["op"] == "click" and s["target_label"].startswith("Edit:") and after.get("op") == "type":
                line, i = f'{line} "{after["text"]}"', i+1
            elif s["op"] == "click" and s["target_label"].startswith("Cmb:") and str(after.get("target_label", "")).startswith("Item:") and after["target_label"] not in listed:
                line, i = f'{line} "{after["target_label"][5:]}"', i+1
            out.append(line)
        elif s["op"] == "type":
            out.append(f't "{s["text"]}"')
        elif s["op"] == "key":
            if out and out[-1].startswith("k "):
                out[-1] += " "+s["keys"]
            else:
                out.append("k "+s["keys"])
        elif s["op"] == "scroll":
            out.append("s down" if s["scroll_delta"] < 0 else "s up")
        else:
            return None
        i += 1
    out = "\n".join(out)
    again = brain.parse_short(out, listed)                  # what he is taught must read back as what was done
    return out if again and again[0] == name and [str(x) for x in again[1].get("steps", [])] == [str(x) for x in steps] else None


async def play(b, http, app, i, seed, noise, rng, ask, most=22, goal=None, start=None):
    """One run. ask(session) -> text. Returns the record with every step he read and wrote."""
    r = (Real if app.startswith("wh:") else Run)(b, app, seed, noise, new_first=rng.random() < .5)
    row = dict(app=app, task=i, seed=seed, noise=noise, ok=False, goal="", steps=[], why="")
    t0 = time.time()
    try:
        await asyncio.wait_for(r.open(), 60)
        wants = [rng.choice(await r.wish(k)) for k in (i if isinstance(i, list) else [i])]
        row["goal"] = goal or joined(wants, rng)
        m = await r.start(row["goal"])
        answer = None
        for turn in range(most):
            prompt = m.prompt()
            text = await ask(m, prompt)
            got = brain.parse_short(text, m.listed)
            wrote = clean(got, m.listed, text) if got else None
            if not wrote:
                m.misses += 1
                row["bad"] = row.get("bad", 0)+1
                if m.misses > 2:
                    row["why"] = "no command: "+text[:80]
                    break
                m.notes = ["That was no command. Answer only with commands like c4."]
                continue
            if got[0] == "act" and m.failed(got[1]["steps"]) and getattr(m, "asked", 0) < 2 and hasattr(m, "his"):
                m.asked, m.misses = getattr(m, "asked", 0)+1, max(1, m.misses)     # as the real Nyx does: ask again
                m.notes = [f"'{'; '.join(map(brain._step, got[1]['steps']))[:160]}' was already tried and did not help. Do something different."]
                m.stuck = True
                continue
            m.asked = 0
            step = dict(read=prompt[-1]["content"], wrote=wrote, controls=len(m.listed), by=getattr(m, "by", ""))
            row["steps"].append(step)
            if (mark := brain.noted(text)) and mark not in m.thoughts:
                m.thoughts.append(mark)
            if m.failed(got[1]["steps"]) if got[0] == "act" else False:
                step["stuck"] = m.stuck = True
                row["again"] = row.get("again", 0)+1
                if row["again"] > 3:
                    row["why"] = "goes round in circles"
                    break
            if await r.act(got):
                answer = got[1]["summary"]
                break
            step["result"] = m.did[-1][:200] if m.did else ""
        row["answer"] = answer
        if answer is None:
            row["why"] = row["why"] or "out of steps"
        else:
            if isinstance(i, list):                         # several wishes in one request: every one must be right
                each = [await r.judge(k, answer) for k in i]
                good, question, row["reference"] = all(x[0] for x in each), any(x[2] for x in each), " + ".join(str(x[1]) for x in each)
            else:
                good, row["reference"], question, same = await r.judge(i, answer)
            row["ok"], row["question"], row["why"] = good, question, "" if good else "check"
        if r.errors:
            row["errors"] = list(dict.fromkeys(r.errors))[:3]
    except Exception as e:
        row["why"] = "broke: "+(str(e)[:160] or type(e).__name__)
    finally:
        if hasattr(r, "key"):
            await r.show("end", ok=row["ok"], why=row["why"][:120])
        await r.close()
    row["s"] = round(time.time()-t0, 1)
    return row


def joined(wants, rng):
    """Two or three wishes as one request, the way people say it."""
    if len(wants) == 1:
        return wants[0]
    wants = [w.strip() for w in wants]
    small = lambda w: w[0].lower()+w[1:] if w[:2] != "I " and w[:2] != "I'" and w[1:2].islower() else w
    bare = [w.rstrip(".") for w in wants]
    kind = rng.randrange(5)
    if kind == 0:
        return " ".join(w if w[-1] in ".?!" else w+"." for w in wants)
    if kind == 1:
        return "; then ".join([bare[0], *map(small, bare[1:])])
    if kind == 2:
        return ", and also ".join([bare[0], *map(small, bare[1:])])
    if kind == 3:
        return " ".join(f"{k}) {w}" for k, w in enumerate(wants, 1))
    return ". After that, ".join([bare[0], *map(small, bare[1:])])+"."


def bundles(apps, n, rng, part):
    """Like pairs, with two or three tasks of the same site."""
    good = json.loads((apps/"good.json").read_text())
    names, out = sorted(a for a in good if len(good[a]) >= 4 and part(a)), []
    while len(out) < n:
        rng.shuffle(names)
        out += [(a, sorted(rng.sample([int(x) for x in good[a]], rng.choice([2, 2, 3]))), rng.randrange(10, 100000)) for a in names]
    return out[:n]


def teacher(http, effort):
    async def ask(m, prompt):
        return await say(http, [{"role": "system", "content": TEACHER}, prompt[-1]], effort, 3000, 0. if not m.misses else .6)
    return ask


def pairs(apps, n, rng, part=None):
    good = json.loads((apps/"good.json").read_text())
    names = sorted(a for a in good if good[a] and (part is None or part(a)))
    out = []
    while len(out) < n:
        rng.shuffle(names)
        for a in names:
            i = rng.choice(list(good[a]))
            out.append((a, int(i), rng.randrange(10, 100000)))
    return out[:n]


async def main():
    if os.name == "nt":                                     # browsers and sites inherit this: the person at the PC goes first
        import ctypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype, k.SetPriorityClass.argtypes = ctypes.c_void_p, (ctypes.c_void_p, ctypes.c_uint32)
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)
    apps, out, n = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), int(sys.argv[3])
    wide, effort = int(sys.argv[4]) if len(sys.argv) > 4 else 24, sys.argv[5] if len(sys.argv) > 5 else "low"
    rng, gate, done, t0 = random.Random(out.name), asyncio.Semaphore(wide), [], time.time()
    async with Browser(apps, int(os.environ.get("NX_PORT", "8914"))) as b, aiohttp.ClientSession() as http:
        ask = teacher(http, effort)

        async def one(a, i, seed, noise):
            async with gate:
                if time.strftime("%H%M") >= os.environ.get("NX_UNTIL", "9999") or (out.parent/"stop").exists():
                    return
                try:
                    row = await asyncio.wait_for(play(b, http, a, i, seed, noise, random.Random(seed), ask, most=int(os.environ.get("NX_MOST", "22"))), 300)
                except asyncio.TimeoutError:                # one stuck page must not hold up the rest
                    print("stuck", a, i, flush=True)
                    return
            done.append(row)
            with open(out, "a", encoding="utf8") as f:
                f.write(json.dumps(row)+"\n")
            if len(done) % 50 == 0:
                print(f"{len(done)}/{n} passed {sum(r['ok'] for r in done)} steps {sum(len(r['steps']) for r in done)} {time.time()-t0:.0f} s ${SPENT[0]:.2f}", flush=True)
        if str(apps) == "wh":                                    # WebHarbor's own training tasks
            good = set(json.loads((wh.ROOT/"good.json").read_text()))
            todo = [(f"wh:{s}", k, rng.randrange(10, 100000), "") for s, k in wh.tasks("train") if s in good]
            rng.shuffle(todo)
            todo = (todo*(n//max(1, len(todo))+1))[:n]
        exam = sys.argv[6] if len(sys.argv) > 6 else ""          # a fixed list of tasks, or: training sites only
        todo = todo if str(apps) == "wh" else json.loads(pathlib.Path(exam).read_text())[:n] if exam else [(*p, rng.choice(NOISE)) for p in (bundles if "many" in out.stem else pairs)(apps, n, rng, lambda a: "hard" in apps.parts or int(a[1:]) % 10 != 7)]
        await asyncio.gather(*(one(*p) for p in todo))
    ok = [r for r in done if r["ok"]]
    print(f"{len(ok)} of {len(done)} passed, {sum(len(r['steps']) for r in ok)} steps kept, {time.time()-t0:.0f} s, ${SPENT[0]:.2f}")

if __name__ == "__main__":
    asyncio.run(main())
