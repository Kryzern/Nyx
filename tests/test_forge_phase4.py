"""Local-only checks. Never connect to a runtime."""
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "forge"))

import phase4_sync
from watch import phase4

HAS_TRAINER = all(find_spec(package) for package in ("torch","transformers"))
if HAS_TRAINER:
    import torch
    from lora import Adapter, correction, disable


class Phase4Tests(unittest.TestCase):
    @unittest.skipUnless(HAS_TRAINER,"Requires the Forge training environment")
    def test_teacher_restored_after_failed_call(self):
        base = torch.nn.Linear(4,3)
        adapter = Adapter(base,rank=2)
        x = torch.randn(2,4)
        torch.testing.assert_close(adapter(x),base(x))
        with torch.no_grad():
            adapter.b.fill_(1.)
        with self.assertRaisesRegex(RuntimeError,"interrupted"):
            with disable({"projection":adapter}):
                torch.testing.assert_close(adapter(x),base(x))
                raise RuntimeError("interrupted")
        self.assertTrue(adapter.enabled)
        self.assertFalse(torch.equal(adapter(x),base(x)))

    @unittest.skipUnless(HAS_TRAINER,"Requires the Forge training environment")
    def test_teacher_only_corrects_verified_misses(self):
        logits = torch.zeros(3,4,42*24,requires_grad=True)
        shifts = torch.full((3,4,42*24,2),.5,requires_grad=True)
        boxes = torch.tensor([[.4,.4,.6,.6]]*3+[[0.,0.,.1,.1]])
        # First proposal wins, second is outside the box, third is malformed,
        # fourth must be ignored because the student already hit the target.
        loss,count = correction(logits,shifts,boxes,[[.5,.5],[.6,.6],None,[.05,.05]])
        self.assertEqual(count,1)
        loss.backward()
        self.assertGreater(logits.grad[:,0].abs().sum(),0)
        self.assertEqual(logits.grad[:,1:].abs().sum(),0)
        self.assertEqual(shifts.grad[:,1:].abs().sum(),0)

    def test_corrupt_transfer_never_marked_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"nyx_phase4"
            root.mkdir()
            (root/"smoke.json").write_text(json.dumps(dict(phase3_sha256="source")))
            run_id = "b"*32
            meta = dict(file="latest-a.pt",sha256=hashlib.sha256(b"good").hexdigest(),step=5)
            state = dict(run_id=run_id,source="source",status="running",ts=1,phase="Training",
                         samples=20,checkpoints={"latest":meta})
            def download(session,name,dest):
                incoming = dest.with_suffix(".incoming")
                incoming.write_bytes(json.dumps(state).encode() if name.endswith(".json") else b"bad")
                return incoming
            with patch.object(phase4_sync,"OUT",root), patch.object(phase4_sync,"download",download):
                with self.assertRaises(IOError):
                    phase4_sync.sync("fake",run_id)
            self.assertTrue(phase4(root.parent)["stale"])
            self.assertIsNone(phase4(root.parent)["verified"])
            self.assertFalse((root/run_id/"latest-a.pt").exists())
