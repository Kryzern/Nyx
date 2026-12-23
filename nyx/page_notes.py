"""Facts about a page that a model working from names and one frame a second keeps missing.

12-23 long tasks: five settings were changed over four sections and only the last was saved, because each section had its own
Save button; and a form that empties itself after sending read as "it did not work", so one person was added four times.
"""
from __future__ import annotations

import os
import re
from typing import Any, Sequence

_SAVE = re.compile(r"(?:save(?: (?:all )?(?:changes|settings|preferences))?|apply(?: changes| settings)?|"
                   r"update (?:settings|preferences|profile))", re.I)
_NOT_ASKED = re.compile(r"\b(?:don'?t|do not|without|never|no need to|before you)\b[^.;]{0,25}\b(?:sav|submit|apply)", re.I)
_STATE = re.compile(r"(.+?) (?:\((on)\)|\[(x| )\])$")
_FIELD = re.compile(r'(.+?) = "(.*?)"')


def save_button(listing: Any) -> str:
    """The page's own Save button, by name, or ''."""
    if not isinstance(listing, str):
        return ""
    for name in re.findall(r"Btn:([^,|]+)", listing):
        if _SAVE.fullmatch(name.strip()):
            return name.strip()
    return ""


def _switches(text: Sequence[str]) -> set[str]:
    """Names of the switches and boxes that are on."""
    out = set()
    for t in text:
        m = _STATE.match(str(t).strip())
        if m and (m[2] or m[3] == "x"):
            out.add(m[1])
    return out


def _pressed(actions: Sequence[Any], kinds: tuple[str, ...]) -> list[str]:
    return [a.target_label.split(":", 1)[1].strip() for a in actions
            if a.op == "click" and (a.target_label or "").startswith(kinds)]


class SaveWatch:
    """What was changed on this page and not saved yet."""

    def __init__(self) -> None:
        self.changed: list[str] = []
        self.button = ""
        self.told = False

    def after(self, goal: str, actions: Sequence[Any], picked: str, before: Sequence[str], now: Sequence[str],
              listing: Any) -> dict[str, str]:
        """Notes for the result of one act."""
        if os.environ.get("SLIP_SAVE_NOTE", "1") == "0" or _NOT_ASKED.search(goal or ""):
            return {}
        saved = any(_SAVE.fullmatch(n) for n in _pressed(actions, ("Btn:",)))
        clicked = {n.lower() for n in _pressed(actions, ("Btn:", "Chk:", "Rad:"))}
        moved = bool(_pressed(actions, ("Link:", "Tab:", "Item:")))
        if moved and self.button and not saved:         # flipped a switch and opened the next section in one go
            self._add(n for n in _switches(before) if n.lower() in clicked)
        gone = moved and self.changed and not saved
        names = {m[1] for t in now for m in [_FIELD.match(str(t))] if m} | {str(t).split(" (")[0].split(" [")[0] for t in now}
        if gone and not any(c in names for c in self.changed):
            lost, button = ", ".join(self.changed), self.button
            self.__init__()
            self.button = save_button(listing)
            return {"left_without_saving": f"You changed {lost} and opened another page without pressing '{button}', so that change "
                                           f"was probably lost. Go back, look, set it again if needed and press '{button}' there. "
                                           "Each section is saved on its own."}
        if saved:
            self.__init__()
            return {}
        button = self.button = save_button(listing)
        if not button:
            return {}
        if picked:
            self._add(m.strip() for m in re.findall(r'(?:^|; )([^=;]+?) = "', picked))
        self._add(n for n in _switches(before) ^ _switches(now) if n.lower() in clicked)
        if not self.changed:
            return {}
        if self.told:
            return {}
        self.told = True
        return {"needs_saving": f"This page has a '{button}' button. Press it before you open another section or finish, "
                                "or the change is lost."}

    def _add(self, names) -> None:
        self.changed += [n for n in names if n not in self.changed]

    def at_done(self) -> str:
        """Why this is not finished yet, once."""
        if not self.changed or not self.button:
            return ""
        why = f"{', '.join(self.changed)} was changed but '{self.button}' has not been pressed, so it is not saved. Press it, then call done."
        self.__init__()
        return why


_AGAIN = re.compile(r"\b(?:again|twice|copies|duplicates?|times|identical|the same)\b", re.I)
_FAILED = re.compile(r"\b(?:error|failed|failure|invalid|try again|could not|couldn't|not sent|required)\b", re.I)


def form_key(actions: Sequence[Any]) -> tuple | None:
    """What a filled form says and the button that sends it, or None."""
    field, filled, button = "", {}, ""
    for a in actions:
        label = (a.target_label or "").strip()
        if a.op == "click" and label.startswith(("Edit:", "Doc:")):
            field = label.split(":", 1)[1].strip().lower()
        elif a.op == "type" and field and (a.text or "").strip():
            filled[field] = " ".join(a.text.split()).lower()
        elif a.op == "click" and label.startswith("Btn:"):
            button = label[4:].strip().lower()
    return (tuple(sorted(filled.items())), button) if filled and button else None


class SentForms:
    """The same filled form is not sent twice (told 'it was sent', the model still sent it three more times)."""

    def __init__(self) -> None:
        self.sent: dict[tuple, int] = {}

    def add(self, actions: Sequence[Any], appeared: Sequence[str]) -> None:
        key = form_key(actions)
        if key and not any(_FAILED.search(str(t)) for t in appeared):
            self.sent.setdefault(key, 0)

    def refuse(self, goal: str, actions: Sequence[Any]) -> str:
        key = form_key(actions)
        if os.environ.get("SLIP_FORM_TWICE", "1") == "0" or key not in self.sent or _AGAIN.search(goal or ""):
            return ""
        self.sent[key] += 1
        if self.sent[key] > 3:                  # it insists: maybe it knows something the page does not say
            return ""
        what = ", ".join(v for _, v in key[0])[:120]
        return (f"Not sent again: this exact form ({what}) already went out with '{key[1]}', and the page emptied it to take the "
                "next one. That part is DONE. Do the next part of the goal, or call done if nothing is left.")


def form_sent(actions: Sequence[Any], sent: set[str], now: Sequence[str]) -> str:
    """The fields just typed into are empty again after the button: the form went out."""
    if os.environ.get("SLIP_FORM_SENT", "1") == "0" or not sent:
        return ""
    empty = {m[1].strip().lower() for t in now for m in [_FIELD.match(str(t))] if m and not m[2].strip()}
    buttons = _pressed(actions, ("Btn:",))
    if not sent <= empty or not buttons:
        return ""
    return (f"The form emptied itself after '{buttons[-1]}', which means it was sent, once. Empty fields are not a failure here: "
            "do not send the same thing again. Go on with the next part.")
