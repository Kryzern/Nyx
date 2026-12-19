"""Only a caller-supplied, visible result can promote a model claim to done."""
from __future__ import annotations

from collections.abc import Sequence


def visible_text(root: int) -> list[str]:
    """Read output labels, never button captions or uncommitted edit fields."""
    try:
        import comtypes.client
        lib = comtypes.client.GetModule("UIAutomationCore.dll")
        auto = comtypes.client.CreateObject(lib.CUIAutomation, interface=lib.IUIAutomation)
        # Text labels plus list/data items (file names in Explorer, rows in lists): content
        # the app shows. Still never button captions or uncommitted edit fields.
        condition = auto.CreateOrCondition(
            auto.CreatePropertyCondition(lib.UIA_ControlTypePropertyId, 50020),
            auto.CreateOrCondition(auto.CreatePropertyCondition(lib.UIA_ControlTypePropertyId, 50007),
                                   auto.CreatePropertyCondition(lib.UIA_ControlTypePropertyId, 50029)))
        labels = auto.ElementFromHandle(root).FindAll(4, condition)
        values = []
        for i in range(min(400, labels.Length)):
            el = labels.GetElement(i)
            if not el.CurrentIsOffscreen:
                value = (el.CurrentName or "").strip()
                if value:
                    values.append(value)
        return values
    except Exception:
        return []


def verdict(expected: str | None, labels: Sequence[str], *, pending=False) -> tuple[str, str]:
    if pending:
        return "unverified", "An edit is still active. Check the target before continuing."
    if not expected or not expected.strip():
        return "unverified", "Model stopped. No independent completion check was supplied."
    if expected.strip() not in labels:
        return "unverified", "Expected output text was not found in the target window."
    return "done", f"Verified visible output: {expected.strip()}"
