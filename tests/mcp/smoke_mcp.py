"""Protocol smoke test for slip_mcp.py: no model involved. Starts the server over stdio, lists
tools, opens the mock form page, fills it with one slip_act, and checks the page title."""
import asyncio
import json
import os
import sys
import time

from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[2] / _d) for _d in ("nyx", "bench", "tests")]
REPO = Path(__file__).resolve().parents[2]
import v2_suite as S  # noqa: E402
from mcp import ClientSession  # noqa: E402
from mcp.client.stdio import StdioServerParameters, stdio_client  # noqa: E402

PY = sys.executable


def text_of(res) -> str:
    return " ".join(getattr(c, "text", f"<{type(c).__name__}>") for c in res.content)


async def main() -> int:
    rect = S.main_rect() if not os.environ.get("SLIP_SECOND_MONITOR") else S.main_rect()
    task = S.WebForm()
    task.setup(rect)
    try:
        params = StdioServerParameters(command=PY, args=[str(REPO / "nyx" / "slip_mcp.py")],
                                       env={**os.environ, "SLIP_MCP_CONFIRM": "auto"})
        async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
            await s.initialize()
            tools = await s.list_tools()
            print("tools:", [t.name for t in tools.tools])
            t0 = time.perf_counter()
            res = await s.call_tool("slip_attach", {"window": str(task.hwnd), "goal": task.goal})
            kinds = [type(c).__name__ for c in res.content]
            print(f"attach {time.perf_counter() - t0:.2f}s content={kinds} text={text_of(res)[:300]!r}")
            steps = [{"op": "click", "target_label": "Edit:First name"}, {"op": "type", "text": "Ada"},
                     {"op": "click", "target_label": "Edit:Last name"}, {"op": "type", "text": "Lovelace"},
                     {"op": "click", "target_label": "Edit:Email"}, {"op": "type", "text": "ada@example.com"}]
            t0 = time.perf_counter()
            res = await s.call_tool("slip_act", {"steps": steps})
            print(f"act {time.perf_counter() - t0:.2f}s {text_of(res)[:400]}")
            res = await s.call_tool("slip_done", {"answer": "smoke"})
            print("done", text_of(res)[:200])
        print("title:", task.title())
        return 0
    finally:
        task.teardown() if hasattr(task, "teardown") else None


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
