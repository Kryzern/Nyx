import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]
import json, os, tempfile, unittest
from pathlib import Path
from unittest import mock
import perms


class BypassTests(unittest.TestCase):
    def _with(self, data, env=None):
        d = tempfile.mkdtemp()
        p = Path(d) / "settings.json"
        p.write_text(json.dumps(data), encoding="utf8")
        e = {k: v for k, v in os.environ.items() if k != "SLIP_BYPASS"}
        if env is not None:
            e["SLIP_BYPASS"] = env
        with mock.patch.object(perms, "SETTINGS", p), mock.patch.dict(os.environ, e, clear=True):
            return perms.bypass()

    def test_setting_turns_it_on(self):
        self.assertTrue(self._with({"permissions": "bypass"}))
        self.assertFalse(self._with({"permissions": "ask"}))
        self.assertFalse(self._with({}))

    def test_env_wins_both_ways(self):
        self.assertFalse(self._with({"permissions": "bypass"}, env="0"))   # suite runs
        self.assertTrue(self._with({}, env="1"))


if __name__ == "__main__":
    unittest.main()
