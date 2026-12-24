"""Passed runs whose answer took counting, comparing or a sum, but that show no working: DeepSeek writes the short note that belongs
before it. python add_notes.py RUNS.jsonl... -> RUNS.notes.json {"line:step": note}"""
import asyncio, json, pathlib, re, sys, time
import aiohttp
from gen_apps import SPENT, say

ASK = """You see what an assistant read, and the correct command it then gave. Decide if that command needed counting, comparing several items, choosing a highest, lowest, latest or cheapest, a sum, or a condition.
If not, reply: NONE
If so, reply with the one-line note it should jot down first: at most 45 words, only facts from what it read, every item that matters with its number, then the result. No sentence about what it is doing.
Examples: paid: Ana, Ben, Lin, Omar = 4 | page 1: Moss Jacket $27, Oat Vest $19 sold out, Fern Coat $31; cheapest in stock Moss Jacket | Table 5 minimum $60, plus 100 = 160 | 85 guests, over 80: so 32A

WHAT IT READ:
{read}

ITS COMMAND: {wrote}
{more}"""


async def main():
    t, gate = time.time(), asyncio.Semaphore(64)
    async with aiohttp.ClientSession() as http:
        for f in map(pathlib.Path, sys.argv[1:]):
            out = f.with_suffix(".notes.json")
            have = json.loads(out.read_text()) if out.exists() else {}
            jobs = []
            for i, l in enumerate(open(f, encoding="utf8")):
                r = json.loads(l)
                if not r["ok"]:
                    continue
                for k, s in enumerate(r["steps"]):
                    last = k == len(r["steps"])-1
                    if f"{i}:{k}" in have or s["wrote"].startswith("#") or s.get("by") == "him" or not (last and r.get("question") or
                       re.search(r"\b(cheapest|highest|lowest|most|least|total|sum|average|how many|count|number of|latest|earliest|oldest|newest|if |plus|minus|double|half|times|whichever|same .* as|biggest|largest|smallest|best)\b", r["goal"], re.I) and not last):
                        continue
                    jobs.append((f"{i}:{k}", s, r, last))

            async def one(key, s, r, last):
                async with gate:
                    said = (await say(http, [{"role": "user", "content": ASK.format(read=s["read"], wrote=s["wrote"], more=f"The true answer: {r.get('reference')}" if last else "")}], "low", 1500)).strip().split("\n")[0].strip("# ")
                have[key] = "" if said.upper().startswith("NONE") or len(said.split()) > 60 else said
            await asyncio.gather(*(one(*j) for j in jobs), return_exceptions=True)
            out.write_text(json.dumps(have))
            print(f"{f.name}: {len(jobs)} steps looked at, {sum(bool(v) for v in have.values())} notes, {time.time()-t:.0f} s, ${SPENT[0]:.2f}")
            for k in [k for k, v in have.items() if v][:5]:
                print("  ", ascii(have[k][:200]))

if __name__ == "__main__":
    asyncio.run(main())
