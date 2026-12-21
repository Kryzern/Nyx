"""No remote connection or release: simulate the two parked notebook kernels."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "forge"))

import handoff
from idle_gpu import idle


def context(memory, **changes):
    record = dict(memory=memory, created=123, cpu=4., kernel=True, children=0)
    record.update(changes)
    return record


class IdleTests(unittest.TestCase):
    def setUp(self):
        self.samples = [(0, {5882: context(420), 6105: context(562)}) for _ in range(3)]

    def test_parked_notebook_contexts_do_not_prevent_release(self):
        self.assertTrue(idle(self.samples, 6105))
        self.assertTrue(idle([(0,{})]*3,6105))

    def test_activity_or_unknown_process_fails_closed(self):
        for change in (dict(kernel=False),dict(cpu=10.),dict(memory=421),
                       dict(created=222),dict(children=1)):
            with self.subTest(change=change):
                other = {**context(420), **change}
                samples = self.samples[:2]+[(0,{5882:other,6105:context(562)})]
                self.assertFalse(idle(samples,6105))
        self.assertFalse(idle([(3,self.samples[0][1]),*self.samples[1:]],6105))
        self.assertFalse(idle(self.samples[:2]+[(0,{})],6105))
        self.assertFalse(idle([(0,{5882:context(4096)})]*3,6105))
        self.assertFalse(idle(self.samples[:1],6105))

    def test_exact_remote_identity_required(self):
        state = dict(run_id="abc",files={"best.pt":"123"})
        for marker, ok in [("NYX_FINISHED abc 123",True),("NYX_FINISHED def 123",False),
                           ("NYX_FINISHED abc 999",False),("",False)]:
            with patch.object(handoff,"call",return_value=marker) as call:
                self.assertEqual(handoff.release_ready(state),ok)
                self.assertEqual(call.call_args.args[0],"exec")

    def test_hold_arrives_during_probe(self):
        with tempfile.TemporaryDirectory() as root, patch.object(handoff,"OUTPUT",Path(root)):
            def hold(_):
                (Path(root)/"HOLD").touch()
                return True
            with (patch.object(handoff,"sync",return_value=dict(status="complete",phase="done",samples=1)),
                  patch.object(handoff,"validate",return_value=True),
                  patch.object(handoff,"release_ready",side_effect=hold),
                  patch.object(handoff,"call") as call,
                  patch.object(handoff.time,"monotonic",side_effect=[0,1,36001]),
                  patch.object(handoff.time,"sleep")):
                self.assertEqual(handoff.watch("abc",True),1)
                call.assert_not_called()
                self.assertTrue((Path(root)/"pending.json").exists())
