"""Passed runs -> training steps. python export.py OUT.jsonl RUNS.jsonl... [--part train|held]"""
import collections, datetime, json, pathlib, random, re, sys
sys.path.insert(0, "F:/Slipstream/nyx")
import nyx1_brain as brain
from student import HELD


def system(rng):
    d = datetime.date(2026, 1, 1)+datetime.timedelta(days=rng.randrange(900))
    return brain.SYSTEM_PLAN+d.strftime(" Today is %A %d %B %Y.")


def rows(files, part, rng, longest=2.2):
    """Of several passed runs of one task on one site, the long ones teach detours: keep runs near the shortest."""
    runs = []
    for f in map(pathlib.Path, files):
        look = f.with_suffix(".audit.json")
        bad = json.loads(look.read_text()) if look.exists() else {}
        look = f.with_suffix(".notes.json")
        notes = json.loads(look.read_text()) if look.exists() else {}
        for i, l in enumerate(open(f, encoding="utf8")):
            if bad.get(str(i)):
                continue
            runs.append(r := json.loads(l))
            mine = []                                       # a note he wrote stands under YOUR NOTES from then on
            for k, s in enumerate(r["steps"]):
                if mine:
                    x = s["read"]
                    at = x.rfind("\nSCREEN NOW (")
                    s["read"] = x[:at].rstrip("\n")+("\n" if "\nYOUR NOTES:\n" in x[:at] else "\n\nYOUR NOTES:\n")+"\n".join(mine)+"\n\n"+x[at+1:]
                if notes.get(f"{i}:{k}"):
                    mine.append(notes[f"{i}:{k}"][:420])
                    s["wrote"] = f"# {mine[-1]}\n{s['wrote']}"
    ok = [r for r in runs if r["ok"] and HELD(r["app"]) == (part == "held")]
    best = collections.defaultdict(lambda: 99)
    for r in ok:
        best[r["app"], str(r["task"])] = min(best[r["app"], str(r["task"])], len(r["steps"]))
    out, why = [], collections.Counter()
    for r in ok:
        if not any(s.get("by") == "him" for s in r["steps"]) and len(r["steps"]) > max(3, best[r["app"], str(r["task"])]*longest):
            why["long run"] += 1
            continue
        rescue = any(s.get("by") == "him" for s in r["steps"])
        first = next((k for k, s in enumerate(r["steps"]) if s.get("by") != "him"), 0)
        for k, s in enumerate(r["steps"]):
            if s.get("by") == "him":                        # his own steps before the rescue may be the mistake
                continue
            last = k == len(r["steps"])-1
            res = s.get("result", "")
            if s.get("stuck") or "DID NOT WORK" in res or ("nothing new" in res and not s["wrote"].startswith(("s ", "k "))):
                why["step that did nothing"] += 1
                continue
            out.append(dict(messages=[{"role": "system", "content": system(rng)}, {"role": "user", "content": s["read"]}], wrote=re.sub(r"^wait \d+$", "wait 1", s["wrote"], flags=re.M), weight=2. if rescue and k < first+2 else 1.5 if last else 1., app=r["app"]))
    return out, len(ok), why


if __name__ == "__main__":
    args = sys.argv[1:]
    part = args[args.index("--part")+1] if "--part" in args else "train"
    files = [a for a in args[1:] if a.endswith(".jsonl")]
    rng = random.Random(4)
    out, n, why = rows(files, part, rng)
    rng.shuffle(out)
    with open(args[0], "w", encoding="utf8") as f:
        for r in out:
            f.write(json.dumps(r)+"\n")
    print(f"{n} runs -> {len(out)} steps for {part}, on {len({r['app'] for r in out})} sites; left out {dict(why)}")
