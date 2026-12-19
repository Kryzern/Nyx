"""The real-failure set: every request Kryzern made in the bar, read back from results/launcher.log.

    python realset.py          writes results/realset/runs.jsonl + results/realset/REALSET.md

One row per bar request: goal, target window, how it ended, calls, seconds, tokens, and every
refusal / error the guards produced (that is where most real runs went wrong). The markdown
groups them by site/app and by failure cause, so the replay tasks are picked from facts.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
LOG = HERE / "results" / "launcher.log"
OUT = HERE / "results" / "realset"

HEADER = re.compile(r"^=== (?:(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) |\[([a-z-]+)\] )?(['\"])(.*)\3\s*$")
CALL = re.compile(r"^\[call (\d+)\] (\d+)ms \| (.*?) \| ([a-z_]+)(?: \| (.*))?$")
WINDOW = re.compile(r"^target window: '(.*)' \((\d+)\)")

SITES = (("youtube", "YouTube"), ("amazon", "Amazon"), ("spotify", "Spotify"), ("gmail", "Gmail"),
         ("discord", "Discord"), ("excalidraw", "Excalidraw"), ("github", "GitHub"), ("claude", "Claude"),
         ("2048", "2048"), ("calculator", "Calculator"), ("explorer", "Explorer"), ("chess", "Chess"),
         ("minecraft", "Minecraft"), ("steam", "Steam"), ("notepad", "Notepad"), ("paint", "Paint"),
         ("terminal", "Terminal"), ("google", "Google"), ("wikipedia", "Wikipedia"))


def site_of(goal: str, window: str) -> str:
    text = f"{goal} {window}".lower()
    for key, name in SITES:
        if key in text:
            return name
    if "chrome" in text or "edge" in text:
        return "Web (other)"
    return "Other"


def cause_of(status: str, reason: str) -> str:
    r = (reason or "").lower()
    for key, name in (("no_target_point", "label not found"), ("unverified_no_label", "point click needs label"),
                      ("surface_requires_point", "page-level label refused"), ("ambiguous_label", "ambiguous label"),
                      ("refusing to type", "typing refused"), ("another window", "wrong window"),
                      ("focused window is not the target", "keys: target not focused"),
                      ("button changed before activation", "target changed"), ("scene: screen changed", "screen changed"),
                      ("leaves the window", "leave-window guard"), ("close button", "leave-window guard"),
                      ("drag", "drag refused"), ("label_mismatch", "label mismatch")):
        if key in r:
            return name
    if status == "wait_refused":
        return "wait refused"
    if status == "repeat_refused":
        return "repeat refused"
    return f"{status}: {r[:40]}" if r else status


def parse() -> list[dict]:
    runs: list[dict] = []
    cur: dict | None = None
    for raw in LOG.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.rstrip()
        m = HEADER.match(line)
        if m:
            cur = {"n": len(runs) + 1, "when": m.group(1) or "", "source": m.group(2) or "bar", "goal": m.group(4),
                   "window": "", "calls": [], "problems": [], "outcome": {}, "done_refusals": [], "voice": [],
                   "said": []}
            runs.append(cur)
            continue
        if cur is None:
            continue
        if (w := WINDOW.match(line)):
            cur["window"] = w.group(1)
        elif (c := CALL.match(line)):
            status, reason = c.group(4), c.group(5) or ""
            call = {"i": int(c.group(1)), "ms": int(c.group(2)), "what": c.group(3)[:200], "status": status,
                    "reason": reason[:240]}
            cur["calls"].append(call)
            if status in ("refused_before_input", "refused", "repeat_refused", "wait_refused", "error", "stalled"):
                cur["problems"].append({**call, "cause": cause_of(status, reason)})
        elif line.startswith("[done?] refused"):
            cur["done_refusals"].append(line[16:200])
        elif line.startswith("[you] "):
            cur["voice"].append(line[6:200])
        elif line.startswith("[nyx] "):
            cur["said"].append(line[len("[nyx] "):200])
        elif line.startswith("{") and '"status"' in line:
            try:
                cur["outcome"] = json.loads(line)
            except ValueError:
                pass
    for r in runs:
        o = r["outcome"]
        r["status"] = o.get("status") or "no_result"
        r["seconds"] = round((o.get("total_ms") or 0) / 1000, 1)
        r["tokens"] = o.get("total_tokens")
        r["site"] = site_of(r["goal"], r["window"])
        r["n_calls"] = len(r["calls"])
    return runs


def report(runs: list[dict]) -> str:
    status = Counter(r["status"] for r in runs)
    causes = Counter(p["cause"] for r in runs for p in r["problems"])
    by_site: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        by_site[r["site"]].append(r)
    out = ["# Real-use set (from results/launcher.log)", "",
           f"{len(runs)} bar requests. Outcomes: " + ", ".join(f"{k} {v}" for k, v in status.most_common()), "",
           "## Where the steps went wrong (refusals and errors, all runs)", "", "| cause | count |", "|---|---|"]
    out += [f"| {k} | {v} |" for k, v in causes.most_common()]
    out += ["", "## By site / app", ""]
    for site, rs in sorted(by_site.items(), key=lambda kv: -len(kv[1])):
        st = Counter(r["status"] for r in rs)
        out += [f"### {site} ({len(rs)})", "", "Outcomes: " + ", ".join(f"{k} {v}" for k, v in st.most_common()), ""]
        for r in rs:
            probs = Counter(p["cause"] for p in r["problems"])
            out.append(f"- #{r['n']} `{r['status']}` {r['n_calls']} calls {r['seconds']}s: {r['goal'][:120]!r}"
                       + (f" — {', '.join(f'{k} x{v}' for k, v in probs.most_common(3))}" if probs else ""))
        out.append("")
    return "\n".join(out)


def main() -> None:
    runs = parse()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "runs.jsonl").open("w", encoding="utf-8") as f:
        for r in runs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (OUT / "REALSET.md").write_text(report(runs), encoding="utf-8")
    print(f"{len(runs)} runs -> {OUT}")


if __name__ == "__main__":
    main()
