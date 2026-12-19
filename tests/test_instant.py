import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]
import unittest

from instant import parse

CHROME, EXPLORER = "Chrome_WidgetWin_1", "CabinetWClass"


class InstantGrammar(unittest.TestCase):
    def keys(self, text, cls=CHROME):
        cmd = parse(text, cls)
        return None if cmd is None else (cmd.keys, cmd.scroll, cmd.text)

    def test_scroll(self):
        self.assertEqual(self.keys("scroll down"), ([], -5, ""))
        self.assertEqual(self.keys("Scroll up a little."), ([], 2, ""))
        self.assertEqual(self.keys("please scroll down a lot"), ([], -15, ""))
        self.assertEqual(self.keys("scroll down 3 times"), ([], -3, ""))
        self.assertEqual(self.keys("a bit further down"), ([], -2, ""))
        self.assertEqual(self.keys("scroll down", EXPLORER), ([], -5, ""))

    def test_browser_only(self):
        self.assertEqual(self.keys("new tab"), (["ctrl+t"], 0, ""))
        self.assertEqual(self.keys("open a new tab please"), (["ctrl+t"], 0, ""))
        self.assertEqual(self.keys("zoom in"), (["ctrl+plus"], 0, ""))
        self.assertEqual(self.keys("refresh the page"), (["f5"], 0, ""))
        self.assertEqual(self.keys("reopen the last closed tab"), (["ctrl+shift+t"], 0, ""))
        self.assertEqual(self.keys("find invoice on this page"), (["ctrl+f"], 0, "invoice"))
        self.assertEqual(self.keys("search the page for invoice"), (["ctrl+f"], 0, "invoice"))
        self.assertEqual(self.keys("find"), (["ctrl+f"], 0, ""))
        self.assertIsNone(parse("new tab", EXPLORER))
        self.assertIsNone(parse("zoom in", "Notepad"))
        self.assertIsNone(parse("find invoice on this page", EXPLORER))

    def test_anywhere(self):
        self.assertEqual(self.keys("go back", EXPLORER), (["alt+left"], 0, ""))
        self.assertEqual(self.keys("undo", EXPLORER), (["ctrl+z"], 0, ""))
        self.assertEqual(self.keys("go to the top"), (["ctrl+home"], 0, ""))
        self.assertEqual(self.keys("page down"), (["pagedown"], 0, ""))

    def test_press(self):
        self.assertEqual(self.keys("press ctrl+s"), (["ctrl+s"], 0, ""))
        self.assertEqual(self.keys("press control s"), (["ctrl+s"], 0, ""))
        self.assertEqual(self.keys("hit enter"), (["enter"], 0, ""))
        self.assertEqual(self.keys("press the escape key"), (["esc"], 0, ""))

    def test_never_instant(self):
        for text in ("close tab", "close this tab", "press ctrl+w", "press alt+f4", "press delete",
                     "press ctrl+d", "delete this", "quit"):
            self.assertIsNone(parse(text, CHROME), text)

    def test_goes_to_model(self):
        for text in ("scroll down until you see the price", "open youtube", "find the cheapest cable and add it",
                     "go back to the search results and open the second one", "what is on screen",
                     "click the blue button", "type hello", "press the big red button", ""):
            self.assertIsNone(parse(text, CHROME), text)


if __name__ == "__main__":
    unittest.main()
