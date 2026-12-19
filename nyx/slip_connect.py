"""Connect Slipstream to a coding agent or AI app as an MCP server, so its model can drive Windows
through Slipstream (window lock, typing checks, sandbox, confirmations).

  python slip_connect.py claude        Claude Code (user scope)
  python slip_connect.py agy           Antigravity CLI
  python slip_connect.py codex         OpenAI Codex CLI (~/.codex/config.toml)
  python slip_connect.py cursor        Cursor (~/.cursor/mcp.json)
  python slip_connect.py desktop       Claude Desktop (claude_desktop_config.json)
  python slip_connect.py json          print the server entry for any other MCP client
  python slip_connect.py remove <client>

Risky steps (send, delete, pay, submit) stay blocked unless SLIP_MCP_CONFIRM=auto is set in the
server's environment, which only the person running it can do.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # the repo (code in nyx/)
PY = str(ROOT / ".venv" / "Scripts" / "python.exe") if (ROOT / ".venv" / "Scripts" / "python.exe").exists() else sys.executable
SERVER = str(ROOT / "nyx" / "slip_mcp.py")
ENTRY = {"command": PY, "args": [SERVER]}
HOME = Path.home()


def _json_file(path: Path, remove: bool) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    if path.exists():
        shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
        data = json.loads(path.read_text(encoding="utf-8") or "{}")
    servers = data.setdefault("mcpServers", {})
    if remove:
        servers.pop("slipstream", None)
    else:
        servers["slipstream"] = ENTRY
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return f"{'removed from' if remove else 'written to'} {path}"


def _codex(remove: bool) -> str:
    path = HOME / ".codex" / "config.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if path.exists():
        shutil.copy2(path, path.with_suffix(".toml.bak"))
    lines, out, skip = text.splitlines(), [], False
    for ln in lines:                                   # drop an old [mcp_servers.slipstream] block
        if ln.strip().startswith("["):
            skip = ln.strip() == "[mcp_servers.slipstream]"
        if not skip:
            out.append(ln)
    if not remove:
        out += ["", "[mcp_servers.slipstream]", f"command = {json.dumps(PY)}", f"args = [{json.dumps(SERVER)}]"]
    path.write_text("\n".join(out).strip() + "\n", encoding="utf-8")
    return f"{'removed from' if remove else 'written to'} {path}"


def _cli(argv: list[str]) -> str:
    p = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", errors="replace", shell=os.name == "nt")
    return (p.stdout + p.stderr).strip()[-400:]


def connect(client: str, remove: bool = False) -> str:
    if client == "claude":
        _cli(["claude", "mcp", "remove", "--scope", "user", "slipstream"])
        return "removed" if remove else _cli(["claude", "mcp", "add", "--scope", "user", "slipstream", "--", PY, SERVER])
    if client == "agy":
        _cli(["agy", "mcp", "remove", "slipstream"])
        return "removed" if remove else _cli(["agy", "mcp", "add", "slipstream", PY, SERVER])
    if client == "codex":
        return _codex(remove)
    if client == "cursor":
        return _json_file(HOME / ".cursor" / "mcp.json", remove)
    if client == "desktop":
        return _json_file(Path(os.environ.get("APPDATA", HOME)) / "Claude" / "claude_desktop_config.json", remove)
    if client == "json":
        return json.dumps({"mcpServers": {"slipstream": ENTRY}}, indent=2)
    raise SystemExit(__doc__)


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    if args[0] == "remove" and len(args) > 1:
        print(connect(args[1], remove=True))
    else:
        print(connect(args[0]))
