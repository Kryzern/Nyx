"""Instant commands: simple requests run as one shortcut, with no model call.

"scroll down", "new tab", "zoom in", "go back", "press ctrl+s" and the like take ~1 s
end to end through the model (connect, frame, decide, act). Matched here, they take a
few milliseconds. Only whole requests in a fixed grammar match; anything else, or any
doubt, goes to the model as before. Tab, reload, zoom and find shortcuts only fire in
a browser window. Closing things (tabs, windows) and deleting are never instant: they
go through the model and its checks.

parse(text, window_class) -> Instant | None
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

BROWSERS = {"Chrome_WidgetWin_1", "MozillaWindowClass"}


@dataclass
class Instant:
    caption: str                       # what the bar shows ("Scrolling down")
    keys: list[str] = field(default_factory=list)
    scroll: int = 0                    # notches, negative = down
    text: str = ""                     # typed after the keys (find bar)


_FILLER = re.compile(r"^(?:(?:please|pls|hey|ok|okay|can you|could you|would you|just|now)\s+)+|"
                     r"(?:\s+(?:please|pls|for me|now|thanks|thank you))+$")
_AMOUNT = {"a little": 2, "a bit": 2, "slightly": 2, "a lot": 15, "way": 15, "all the way": 40}

_BROWSER_ONLY = [
    (r"(?:open )?(?:a )?new tab", "Opening a new tab", ["ctrl+t"]),
    (r"(?:go to |switch to )?(?:the )?next tab", "Next tab", ["ctrl+tab"]),
    (r"(?:go to |switch to )?(?:the )?(?:previous|prev|last) tab", "Previous tab", ["ctrl+shift+tab"]),
    (r"(?:re-?open|restore) (?:the )?(?:last |closed )*tab", "Reopening the closed tab", ["ctrl+shift+t"]),
    (r"(?:reload|refresh)(?: (?:the )?page)?", "Reloading", ["f5"]),
    (r"zoom in", "Zooming in", ["ctrl+plus"]),
    (r"zoom out", "Zooming out", ["ctrl+minus"]),
    (r"(?:reset (?:the )?zoom|zoom (?:to )?100(?: ?%| percent)?|actual size)", "Resetting zoom", ["ctrl+0"]),
    (r"(?:open )?(?:the )?find(?: bar)?", "Opening find", ["ctrl+f"]),
    (r"(?:go )?forward", "Going forward", ["alt+right"]),
]
_ANYWHERE = [
    (r"(?:go )?back", "Going back", ["alt+left"]),
    (r"page down", "Page down", ["pagedown"]),
    (r"page up", "Page up", ["pageup"]),
    (r"(?:scroll |go )?(?:to (?:the )?)?top(?: of (?:the )?page)?", "Going to the top", ["ctrl+home"]),
    (r"(?:scroll |go )?(?:to (?:the )?)?bottom(?: of (?:the )?page)?", "Going to the bottom", ["ctrl+end"]),
    (r"undo(?: that)?", "Undoing", ["ctrl+z"]),
    (r"redo(?: that)?", "Redoing", ["ctrl+y"]),
    (r"select all", "Selecting all", ["ctrl+a"]),
    (r"copy(?: (?:that|it|this))?", "Copying", ["ctrl+c"]),
    (r"paste(?: (?:that|it|this))?", "Pasting", ["ctrl+v"]),
]
# Never instant, even through "press": these close, quit or delete.
_NEVER = {"ctrl+w", "ctrl+f4", "alt+f4", "ctrl+q", "delete", "shift+delete", "ctrl+d", "ctrl+shift+w"}
_PRESS_OK = re.compile(r"^(?:(?:ctrl|alt|shift)\+)*(?:[a-z0-9]|f(?:[1-9]|1[0-2])|enter|esc|escape|tab|space|"
                       r"up|down|left|right|home|end|pageup|pagedown|backspace|plus|minus)$")


def _clean(text: str) -> str:
    t = " ".join(text.casefold().strip().rstrip(".!?").split())
    prev = None
    while prev != t:
        prev, t = t, _FILLER.sub("", t).strip()
    return t


def parse(text: str, window_class: str = "") -> Instant | None:
    t = _clean(text or "")
    if not t or len(t) > 60:
        return None
    m = re.fullmatch(r"(?:scroll|go) (down|up)(?: (a little|a bit|slightly|a lot|way|all the way|(\d{1,2})(?: times| notches)?))?"
                     r"|(a little|a bit|slightly|a lot|way) (?:further |more )?(down|up)", t)
    if m:
        direction = m.group(1) or m.group(5)
        amount = m.group(2) or m.group(4) or ""
        n = int(m.group(3)) if m.group(3) else _AMOUNT.get(amount, 5)
        return Instant(f"Scrolling {direction}", scroll=-n if direction == "down" else n)
    m = re.fullmatch(r"(?:press|hit|tap) (?:the )?([a-z0-9+ ]{1,30}?)(?: key)?", t)
    if m:
        combo = (m.group(1).replace(" + ", "+").replace(" plus ", "+").replace("control", "ctrl")
                 .replace("escape", "esc").replace("return", "enter").replace("page down", "pagedown")
                 .replace("page up", "pageup").replace(" ", "+"))
        if combo in _NEVER or not _PRESS_OK.match(combo):
            return None
        return Instant(f"Pressing {combo}", keys=[combo])
    browser = window_class in BROWSERS
    if browser:
        # Only when the words say "on the page": "find the cheapest cable" is a task, not a search.
        m = (re.fullmatch(r"(?:search|look) (?:on )?(?:the|this) page for (.{1,40})", t)
             or re.fullmatch(r"find (.{1,40}?) (?:on|in) (?:the|this) page", t))
        if m:
            return Instant(f"Finding {m.group(1)}", keys=["ctrl+f"], text=m.group(1))
    for pattern, caption, keys in (_BROWSER_ONLY if browser else []) + _ANYWHERE:
        if re.fullmatch(pattern, t):
            return Instant(caption, keys=list(keys))
    return None
