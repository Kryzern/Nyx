import asyncio
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nyx"))
from nyx1_brain import Session, parse


def call(inner):
    return f"Next.\n<tool_call>\n{inner}\n</tool_call>"


class Parse(unittest.TestCase):
    def test_forms(self):
        want = ("act", {"steps": [{"op": "click", "target_label": "Btn:Save"}, {"op": "type", "text": "Ada"}]})
        self.assertEqual(parse(call('<function=act>\n<parameter=steps>\n[{"op":"click","target_label":"Btn:Save"},{"op":"type","text":"Ada"}]\n</parameter>\n</function>')), want)
        self.assertEqual(parse(call('<function=act>\n<parameter=steps>\n["click","Btn:Save","type","Ada"]\n</parameter>\n</function>')), want)
        self.assertEqual(parse(call('<function=click>\n<parameter=target_label>\nBtn:Save\n</parameter>\n</function>')),
                         ("act", {"steps": [{"op": "click", "target_label": "Btn:Save"}]}))
        self.assertEqual(parse('{"name":"done","arguments":{"summary":"3 left"}}'), ("done", {"summary": "3 left"}))

    def test_not_a_call(self):
        for bad in ("I am done.", call("<function=format_disk>\n</function>"), call("<function=act>\n<parameter=steps>\n[]\n</parameter>\n</function>")):
            self.assertIsNone(parse(bad))


class Memory(unittest.TestCase):
    def test_controls_and_pages(self):
        s = Session("order it")
        asyncio.run(s.send_realtime_input(text="rules\nVisible controls: Btn:A, Link:Cart (0)\nText cursor now: none"))
        self.assertEqual(s.controls, ["Btn:A", "Link:Cart (0)"])
        s.open = ("act", "click Btn:A")
        asyncio.run(s.send_tool_response(function_responses=[{"name": "act", "response": {
            "ok": True, "visible_controls": {"same_as_before_except": {"new": ["Link:Cart (1)"], "gone": ["Link:Cart (0)"]}},
            "screen_text_now": ['Address and search bar = "mail"', "Send to Porto"], "text_changed": {"appeared": ["Added"]}}}]))
        self.assertEqual(s.controls, ["Link:Cart (1)", "Btn:A"])
        s.result("act", {"screen_text_now": ['Address and search bar = "shop"', "Welcome"]})
        text = s.prompt()[1]["content"]
        self.assertIn("[mail] Send to Porto", text)
        self.assertIn("click Btn:A -> worked, now: Link:Cart (1); Added", text)
        self.assertIn("Welcome", text)


if __name__ == "__main__":
    unittest.main()
