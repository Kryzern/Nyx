"""CPU-only checks for region targets, interrupted writes and Forge telemetry."""
from importlib.util import find_spec
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "forge"))

from watch import phase3

HAS_TRAINER = all(find_spec(name) for name in ("torch","transformers"))
if HAS_TRAINER:
    import torch
    from holo import REVISION
    from region_train import Run, region_loss


class RegionTests(unittest.TestCase):
    @unittest.skipUnless(HAS_TRAINER,"Requires the Forge training environment")
    def test_region_crossing_two_cells(self):
        scores = torch.zeros(1,1,4,requires_grad=True)
        shifts = torch.full((1,1,4,2),.5,requires_grad=True)
        loss = region_loss(scores,shifts,torch.tensor([[.125,0,.625,.5]]),(2,2))
        loss.backward()
        # The top cells contain 75% and 25% of the target. Each offset
        # should move toward the part of the button inside its own cell.
        torch.testing.assert_close(scores.grad,torch.tensor([[[-.5,0,.25,.25]]]))
        self.assertLess(shifts.grad[0,0,0,0],0)
        self.assertGreater(shifts.grad[0,0,1,0],0)
        self.assertEqual(shifts.grad[0,0,2:].abs().sum(),0)

    @unittest.skipUnless(HAS_TRAINER,"Requires the Forge training environment")
    def test_resume_and_corruption(self):
        with tempfile.TemporaryDirectory() as root:
            run = Run.__new__(Run)
            run.folder = Path(root)
            run.saved = {}
            run.index = run.folder/"checkpoints.json"
            run.manifest = "sample"
            run.state = dict(run_id=run.folder.name,manifest=run.manifest,
                             model=REVISION,step=1,samples=4)
            run.g = SimpleNamespace(probes=torch.nn.Linear(2,2),spatial=torch.nn.Linear(2,2))
            run.opt = torch.optim.AdamW(run.g.probes.parameters())
            run.g.probes(torch.ones(1,2)).sum().backward()
            run.opt.step()
            expected = run.g.probes.weight.detach().clone()
            run.save()
            run.g.probes.reset_parameters()
            run.opt.state.clear()
            run.load("latest")
            torch.testing.assert_close(run.g.probes.weight,expected)
            self.assertTrue(run.opt.state)
            previous = run.folder/run.saved["latest"]["file"]
            run.save()
            current = run.folder/run.saved["latest"]["file"]
            self.assertNotEqual(previous,current)
            current.write_bytes(b"incomplete")
            with self.assertRaisesRegex(ValueError,"verification failed"):
                run.load("latest")

    def test_missing_heartbeat_does_not_fake_a_live_run(self):
        with tempfile.TemporaryDirectory() as root, patch("watch.time.time",return_value=1000):
            folder = Path(root)/"nyx_region"
            run_id = "a"*32
            (folder/run_id).mkdir(parents=True)
            (folder/"current.json").write_text(json.dumps(dict(run_id=run_id)))
            path = folder/run_id/"status.json"
            path.write_text(json.dumps(dict(ts=900,status="running")))
            self.assertTrue(phase3(Path(root))["stale"])
            path.write_text(json.dumps(dict(ts=900,status="complete")))
            self.assertFalse(phase3(Path(root))["stale"])
