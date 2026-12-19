"""Single outbound Gemini boundary. Never serialize request or response bodies."""
import json
import os
import re
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path


LIVE = "gemini-4-live"
HYDROGEN = "gemini-4-hydrogen"
LIVE1 = "gemini-live-1"            # 12-16 release; opt-in only (SLIPSTREAM_ALLOW_LIVE1=1), 5 RPM
AUDIT = (Path(__file__).resolve().parents[1] / "results") / "model-audit.jsonl"


class Audit:
    def __init__(self, model, purpose, provider="google"):
        # A mistyped --model can contain a URL, credentials or arbitrary text.
        pattern = r"gemini-[a-z0-9.-]{1,72}" if provider == "google" else r"[a-zA-Z0-9_.:/-]{1,100}"
        safe = (isinstance(model, str) and re.fullmatch(pattern, model)
                and not model.startswith(("AIza", "sk-", "http")))
        self.fields = dict(provider=provider, model=model if safe else "[invalid]",
                           purpose=purpose, session=uuid.uuid4().hex)

    def record(self, event):
        row = dict(self.fields, utc=datetime.now(timezone.utc).isoformat(timespec="milliseconds"), event=event)
        AUDIT.parent.mkdir(exist_ok=True)
        with AUDIT.open("a", encoding="utf8") as out:
            out.write(json.dumps(row, separators=(",", ":")) + "\n")


def authorize(model, purpose, *, reasoning=False):
    allowed = model == LIVE or (model == LIVE1 and os.getenv("SLIPSTREAM_ALLOW_LIVE1") == "1")
    if reasoning:
        allowed = (model == HYDROGEN and purpose == "mergebench"
                   and os.getenv("SLIPSTREAM_ALLOW_HYDROGEN") == "1")
    if not allowed:
        Audit(model, purpose).record("blocked")
        raise PermissionError("Cloud model blocked. Only gemini-4-live is enabled by default. "
                              "Hydrogen requires explicit opt-in for mergebench only.")


class LiveSession:
    def __init__(self, session, audit):
        self.session = session
        self.audit = audit

    def receive(self):
        return self.session.receive()

    async def send_realtime_input(self, **kwargs):
        kind = next((key for key in ("video", "audio", "text") if key in kwargs), "other")
        self.audit.record("send." + kind)
        await self.session.send_realtime_input(**kwargs)

    async def send_client_content(self, **kwargs):
        self.audit.record("send.turn")
        await self.session.send_client_content(**kwargs)

    async def send_tool_response(self, **kwargs):
        self.audit.record("send.tool_response")
        await self.session.send_tool_response(**kwargs)


@asynccontextmanager
async def connect(client, purpose, config, *, model=LIVE):
    authorize(model, purpose)
    audit = Audit(model, purpose)
    audit.record("connect")
    try:
        async with client.live.connect(model=model, config=config) as session:
            audit.record("connected")
            yield LiveSession(session, audit)
    finally:
        audit.record("ended")


async def generate_hydrogen(client, *, contents, config):
    authorize(HYDROGEN, "mergebench", reasoning=True)
    audit = Audit(HYDROGEN, "mergebench")
    audit.record("generate_content")
    result = await client.models.generate_content(model=HYDROGEN, contents=contents, config=config)
    audit.record("completed")
    return result
