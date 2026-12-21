"""No GPU or application input needed for the selector regressions."""
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"forge"))

HAS_TRAINER = all(find_spec(p) for p in ("torch","transformers"))
if HAS_TRAINER:
    from PIL import Image
    from multizoom import candidates, features, select, views
    from phase6 import fit, paired, pairs


@unittest.skipUnless(HAS_TRAINER,"Requires Forge CUDA Python dependencies")
class MultiZoomTests(unittest.TestCase):
    def test_separated_peak_and_native_edge(self):
        peaks = [(.01,.01,.12),(.02,.02,.1),(.99,.99,.08)]
        self.assertEqual(views((3840,2160),peaks),[
            ("native",(0,0,1344,768)),("detail",(0,0,672,384)),
            ("alternate",(2496,1392,3840,2160))])
        self.assertEqual(views((1280,720),[(.5,.5,.21)]),[])

    def test_padding_is_not_an_action_and_no_label_leakage(self):
        global_view = [[.5,.5,.05],[.51,.5,.04]]
        outside = [[.99,.99,.8],[.5,.6,.1]]
        detail = [[.5,.5,.5],[.5,.6,.05]]
        with patch("multizoom.predict",side_effect=[[global_view],[outside,detail]]):
            row = candidates(None,Image.new("RGB",(1280,720)),"button")
        self.assertEqual([p["kind"] for p in row["points"]],["global","detail"])
        self.assertEqual(row["points"][-1]["xy"],[.5,.5])
        self.assertEqual(features(row),features(dict(row,box=[0,0,.1,.1],label="not a button")))

    def test_pairwise_fit_ignores_all_miss_and_all_hit(self):
        rows = []
        for box in ([0,0,.2,.2],[0,0,1,1],[.6,.6,.8,.8]):
            points = [dict(xy=[x,x],confidence=.5,kind=k,edge=.1,margin=.4,nearby=.6)
                      for x,k in ((.4,"global"),(.1,"detail"),(.3,"native"))]
            rows.append(dict(size=[2560,1440],points=points,box=box))
        x,mass = pairs(rows)
        self.assertEqual(len(x),2)
        self.assertEqual(mass.sum().item(),1.)
        rule = fit(x,mass,.01)
        self.assertEqual(select(rows[-1],rule)["kind"],"detail")

    def test_exact_paired_probability(self):
        self.assertEqual(paired([(True,True)])["p"],1.)
        self.assertAlmostEqual(paired([(True,False)]*6)["p"],.03125)
