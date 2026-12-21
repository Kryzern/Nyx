"""CPU checks for preservation, deployment math and the Phase 4B release boundary."""
from importlib.util import find_spec
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"forge"))

import phase4b_handoff as handoff

HAS_TRAINER = all(find_spec(name) for name in ("torch","transformers"))
if HAS_TRAINER:
    import torch
    from lora import Adapter
    from phase4b import preservation, schedule
    from phase4b_eval import merge, paired


@unittest.skipUnless(HAS_TRAINER,"Requires the Forge training environment")
class ContinuationTests(unittest.TestCase):
    def test_preserve_only_correct_targets(self):
        ref = torch.zeros(3,2,42*24)
        ref[:,:,0] = 7
        new = torch.zeros_like(ref,requires_grad=True)
        offset = torch.full((*ref.shape,2),.5)
        labels = torch.tensor([[0.,0.,.1,.1],[.5,.5,.7,.7]])
        penalty,count = preservation(new,offset,(ref,offset),labels)
        penalty.backward()
        self.assertEqual(count,1)
        self.assertLess(new.grad[:,0,0].max(),0)
        self.assertEqual(new.grad[:,1].abs().sum(),0)

    def test_merge_matches_additive_adapter(self):
        base = torch.nn.Linear(5,4)
        adapter = Adapter(base,rank=2)
        with torch.no_grad():
            adapter.b.normal_()
        x = torch.randn(3,5)
        expected = adapter(x)
        block = SimpleNamespace(self_attn=SimpleNamespace(q_proj=adapter))
        net = SimpleNamespace(model=SimpleNamespace(layers=[block]),depth=1,
                              adapters={"1.self_attn.q_proj":adapter})
        merge(net)
        torch.testing.assert_close(block.self_attn.q_proj(x),expected)
        self.assertIs(block.self_attn.q_proj,base)

    def test_cosine_schedule_and_incomplete_tail(self):
        steps = len(range(0,2500,8))
        rates = [schedule(i,steps) for i in range(steps)]
        self.assertEqual(steps,313)
        self.assertEqual(rates,sorted(rates,reverse=True))
        self.assertAlmostEqual(rates[0],1.)
        self.assertAlmostEqual(rates[-1],.1)

    def test_pairing_rejects_changed_label(self):
        row = dict(image="screen",label="a",box=[0,0,1,1],hit=True)
        with self.assertRaises(ValueError):
            paired([row],[dict(row,label="b")])


class ReleaseBoundaryTests(unittest.TestCase):
    def test_hold_and_wrong_vm_never_stop(self):
        for hold in (True,False):
            with tempfile.TemporaryDirectory() as tmp, patch.object(handoff,"OUT",Path(tmp)):
                folder = Path(tmp)/("b"*32)
                folder.mkdir()
                (folder/"status.json").write_text(json.dumps({"status":"complete"}))
                if hold:
                    (folder/"HOLD").touch()
                args = SimpleNamespace(run_id=folder.name,session="trial",until=10,
                                       release_endpoint="assigned")
                with (patch.object(handoff,"call",return_value="[trial] other |") as cli,
                      patch.object(handoff,"idle",return_value=True),
                      patch.object(handoff,"sync",return_value="complete"),
                      patch.object(handoff,"finalize",return_value={"status.json":"hash"}),
                      patch.object(handoff.time,"sleep",side_effect=TimeoutError),
                      patch.object(handoff.time,"time",return_value=1)):
                    with self.assertRaises(TimeoutError if hold else ValueError):
                        handoff.watch(args)
                    self.assertNotIn("stop",[c.args[0] for c in cli.call_args_list])
                    self.assertFalse((folder/"release.json").exists())
