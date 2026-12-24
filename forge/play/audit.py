"""A second look at runs that passed: did the player really do exactly what was asked, and is the answer true?
python audit.py RUNS.jsonl  -> RUNS.audit.json {line number: "" or what is wrong}"""
import asyncio, json, pathlib, sys, time
import aiohttp
from gen_apps import SPENT, say

ASK = """A user gave a request to an assistant that operates a website. Judge the run strictly.
REQUEST: {goal}
WHAT IT DID (command -> what the page showed):
{steps}
FINAL ANSWER TO THE USER: {answer}
A CORRECT ANSWER WOULD BE: {reference}

Reply with one line. OK if every part of the request was done or answered correctly, nothing extra was changed, sent or bought, and the final answer is true, complete and does not hedge between options.
Otherwise: BAD: and the reason in at most 12 words. The reference may be worded differently or say only "Done."; that is fine."""


async def main():
    f = pathlib.Path(sys.argv[1])
    out = f.with_suffix(".audit.json")
    have = json.loads(out.read_text()) if out.exists() else {}
    rows = [(i, json.loads(l)) for i, l in enumerate(open(f, encoding="utf8"))]
    todo, gate, t = [(i, r) for i, r in rows if r["ok"] and str(i) not in have], asyncio.Semaphore(48), time.time()

    async def one(http, i, r):
        steps = "\n".join(f"{k}. {s['wrote'][:400]} -> {s.get('result', '').split(' -> ')[-1][:260]}  [{s.get('result', '').split(' -> ')[0][:200]}]" for k, s in enumerate(r["steps"][:-1], 1))
        async with gate:
            said = await say(http, [{"role": "user", "content": ASK.format(goal=r["goal"], steps=steps[:7000], answer=r["answer"], reference=r.get("reference"))}], "low", 1500)
        have[str(i)] = "" if said.strip().upper().startswith("OK") else said.strip()[:160] or "no verdict"
    async with aiohttp.ClientSession() as http:
        await asyncio.gather(*(one(http, i, r) for i, r in todo), return_exceptions=True)
    out.write_text(json.dumps(have))
    bad = [v for v in have.values() if v]
    print(f"{len(have)} passed runs looked at, {len(bad)} thrown out, {time.time()-t:.0f} s, ${SPENT[0]:.2f}")
    for v in bad[:8]:
        print("  ", ascii(v))

if __name__ == "__main__":
    asyncio.run(main())
