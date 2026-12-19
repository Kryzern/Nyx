"""Coding agents driving Slipstream over MCP: Claude Code (Haiku, effort medium) and agy
(gemini-4-hydrogen-medium), each in two modes on the structured web-form task:
  delegate  the agent calls slip_run_task (Slipstream's Gemini Live agent does the task)
  direct    the agent's own model drives: slip_attach -> slip_act ... -> slip_done
Success = the page's own result title (task.check), independent of what the agent says.

Usage: python tests/mcp/agents_mcp.py [claude|agy] [delegate|direct] [repeats]
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / _d) for _d in ("nyx", "bench", "tests")]
REPO = Path(__file__).resolve().parents[2]
import v2_suite as S  # noqa: E402

PY = sys.executable
SERVER = str(REPO / "nyx" / "slip_mcp.py")
WORK = REPO / "tests" / "mcp" / "work"
WORK.mkdir(parents=True, exist_ok=True)
OUT = REPO / "results" / "mcp_agents.jsonl"

DELEGATE = ("Use the slipstream MCP server. Call slip_run_task exactly once with window={w!r} and this goal, "
            "then report its status and answer. Do not use any other tool.\nGoal: {goal}")
DIRECT = ("Use the slipstream MCP server to do this task yourself, step by step: call slip_attach with "
          "window={w!r} and the goal, then slip_act (put several steps in one act when you know them), "
          "read each result, and call slip_done when the page shows it is finished. Do not use "
          "slip_run_task or any non-slipstream tool.\nGoal: {goal}")


def claude_cmd(prompt: str) -> list[str]:
    cfg = WORK / "claude_mcp.json"
    cfg.write_text(json.dumps({"mcpServers": {"slipstream": {
        "command": PY, "args": [SERVER], "env": {"SLIP_MCP_CONFIRM": "auto"}}}}))
    return ["claude", "-p", prompt, "--model", "haiku", "--effort", "medium", "--mcp-config", str(cfg),
            "--strict-mcp-config", "--allowedTools", "mcp__slipstream__*", "--output-format", "json"]


def agy_cmd(prompt: str) -> list[str]:
    # Only the Slipstream tools are pre-approved (no blanket skip-permissions).
    tools = ["slip_windows", "slip_attach", "slip_act", "slip_observe", "slip_done", "slip_instant", "slip_run_task"]
    settings = json.dumps({"permissions": {"allow": [f"mcp(slipstream/{t})" for t in tools]}})
    return ["agy", "-p", prompt, "--model", "gemini-4-hydrogen-medium", "--output-format", "json",
            "--settings", settings, "--print-timeout", "600s"]


def one(client: str, mode: str) -> dict:
    rect = S.main_rect()
    task = S.WebForm()
    task.setup(rect)
    try:
        tmpl = DELEGATE if mode == "delegate" else DIRECT
        prompt = tmpl.format(w=str(task.hwnd), goal=task.goal)
        cmd = claude_cmd(prompt) if client == "claude" else agy_cmd(prompt)
        t0 = time.perf_counter()
        try:
            p = subprocess.run(cmd, cwd=WORK, capture_output=True, text=True, encoding="utf-8", errors="replace",
                               timeout=600, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            out, code = p.stdout + "\n" + p.stderr, p.returncode
        except subprocess.TimeoutExpired as e:
            out, code = str(e.stdout or "")[-3000:], -9
        wall = round(time.perf_counter() - t0, 1)
        ok, detail = task.check({})
        meta = {}
        try:
            j = json.loads(p.stdout) if code != -9 else {}
            meta = {k: j.get(k) for k in ("num_turns", "duration_ms", "total_cost_usd", "is_error") if k in j}
            meta["result"] = str(j.get("result") or j.get("response") or "")[:300]
        except Exception:
            meta["tail"] = out[-600:]
        row = {"client": client, "mode": mode, "ok": ok, "wall_s": wall, "detail": detail, "exit": code,
               "ts": time.time(), **meta}
        with OUT.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return row
    finally:
        task.teardown() if hasattr(task, "teardown") else None


if __name__ == "__main__":
    client, mode = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    for _ in range(n):
        r = one(client, mode)
        print(json.dumps(r)[:700], flush=True)
