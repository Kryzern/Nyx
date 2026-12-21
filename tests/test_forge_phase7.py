"""Focused tests of the locked student, cost routing, trace validation and recovery."""
from importlib.util import find_spec
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"forge"))

TRAINER = all(find_spec(name) for name in ("torch","transformers"))
if TRAINER:
    import torch
    from phase7_eval import score
    from phase7_policy import choose, route
    from phase7_student import Student, supervision

if TRAINER and find_spec("playwright"):
    from blender_check import propose_rotation, rotation, transform_grammar
    from phase7_recovery import update


@unittest.skipUnless(TRAINER,"Requires Forge Python")
class Phase7Tests(unittest.TestCase):
    def test_zero_residual_preserves_original_distribution(self):
        head = Student()
        prob = torch.rand(2,1008).softmax(-1)
        shift = torch.rand(2,1008,2).clamp(.001,.999)
        logits,offset = head(torch.randn(2,480,24,42),prob,shift)
        torch.testing.assert_close(prob,logits.softmax(-1))
        torch.testing.assert_close(shift,offset)

    def test_distillation_filters_teacher_misses(self):
        example = dict(box=[0,0,.5,.5],points=[dict(xy=[.7,.7])])
        targets = [dict(xy=p,kind="detail") for p in ([.7,.7],[.5,.4],[.4,.4])]
        with patch("phase7_student.select",side_effect=targets):
            _,weights = supervision([example]*3,{})
        self.assertEqual(weights.tolist(),[0.,0.,1.])

    def test_routing_charges_only_available_actions(self):
        base = dict(kind="global",confidence=.2,margin=.3,nearby=.4,edge=.1)
        policy = dict(cost=.1,values=[[.22]+[0]*11,[.34]+[0]*11])
        self.assertEqual(route(base,(2560,1440),0,policy),"direct")
        self.assertEqual(route(base,(2560,1440),2,policy),"full")
        self.assertEqual(route(base,(2560,1440),3,policy),"detail")
        self.assertEqual(route(base,(2560,1440),2,dict(policy,cost=.5)),"direct")
        self.assertEqual(choose(dict(points=[base]),None,"detail",policy),base)

    def test_changed_reference_or_invalid_coordinates_fail_closed(self):
        r = dict(box=[0,0,.5,.5],label="X",image="im",xy=[.3,.4],
                 student_xy=[.4,.3],global_xy=[.7,.7],view="student",action="direct",crops=0)
        prior = dict(r,hit=True)
        self.assertEqual(score([r],[prior])["student"]["wins"],1)
        for bad in (dict(prior,label="Y"),dict(prior,hit=False)):
            with self.assertRaises(ValueError):
                score([r],[bad])
        with self.assertRaises(ValueError):
            score([dict(r,student_xy=[float("nan"),.5])],[prior])

    @unittest.skipUnless(find_spec("playwright"),"Requires Chrome harness dependencies")
    def test_format_retry_never_supplies_missing_enter(self):
        bad = '{"keys":"R","axis":"Z","number":"45"}'
        for raw in (bad,'{"keys":"R Z 45"}','{"keys":"R Z 45 Enter","keys":"G"}',
                    '{"keys":"G R Z 45 Enter"}','{"keys":"R Z 45 Enter G"}'):
            self.assertIsNone(rotation(raw))
        with tempfile.TemporaryDirectory() as tmp, patch("blender_check.transform_grammar"):
            with patch("blender_check.decide",side_effect=[bad,'{"keys":"R Y 9 Enter"}']):
                self.assertEqual(propose_rotation(Mock(),None,Path(tmp)),"RY9")
            with patch("blender_check.decide",return_value=bad) as decide:
                self.assertEqual(propose_rotation(Mock(),None,Path(tmp)),"ESC")
                self.assertEqual(decide.call_count,2)

    @unittest.skipUnless(find_spec("playwright"),"Requires Chrome harness dependencies")
    def test_retry_grammar_does_not_prescribe_transform_axis_or_commit(self):
        class Tokenizer:
            eos_token_id = 0

            def __call__(self,strings,**kwargs):
                return {"input_ids":[list(map(ord,s)) for s in strings]}
        allowed = transform_grammar(Tokenizer())
        def choices(prefix):
            return set(map(chr,allowed(list(map(ord,prefix)))))
        self.assertEqual(choices('{"keys":"'),set("GRS"))
        self.assertEqual(choices('{"keys":"S '),set("XYZ"))
        self.assertEqual(choices('{"keys":"G X 998 E'),set("ns"))

    @unittest.skipUnless(find_spec("playwright"),"Requires Chrome harness dependencies")
    def test_recovery_delayed_reward(self):
        table = {}
        update(table,[("dialog","wait",-.08,"ready"),("ready","retry",.82,None)],rate=1.)
        self.assertGreater(table["dialog"]["wait"],table["dialog"]["stop"])
        update(table,[("ready","retry",-5,None)],rate=1.)
        self.assertLess(table["ready"]["retry"],table["ready"]["stop"])
