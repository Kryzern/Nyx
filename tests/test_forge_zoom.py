"""Geometry, decision and cache regressions; no desktop access."""
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"forge"))

HAS_TRAINER = all(find_spec(p) for p in ("torch","transformers"))
if HAS_TRAINER:
    from PIL import Image
    import torch
    from innerzoom import DETAIL, choose, crop_point, gate, locate, regions, window
    from phase5_recall import coverage
    from zoom_runtime import VisionCache


@unittest.skipUnless(HAS_TRAINER,"Requires the Forge training environment")
class ZoomTests(unittest.TestCase):
    def test_bottom_right_and_padded_axis(self):
        rect = window((1920,720),(1.,1.))
        self.assertEqual(rect,(576,0,1920,768))
        point = crop_point((.5,.5),rect,(1920,720))
        self.assertEqual(point,[1248/1920,384/720])
        rule = dict(threshold=.1,ratio=.5)
        coarse = [.94,.97,.05]
        # A confident prediction in a black border can never authorize a click.
        self.assertEqual(choose(coarse,[.99,1.04,.99],(1920,720),rule),(coarse,False))
        self.assertTrue(gate((1345,768),.99,rule))
        self.assertFalse(gate(DETAIL,.10,rule))

    def test_native_crop_not_resampled(self):
        image = Image.new("RGB",(2560,1440))
        image.putpixel((1280,720),(1,2,3))
        def forward(net,views,labels):
            self.assertEqual(views[0].size,DETAIL)
            if net:
                self.assertEqual(views[0].getpixel((672,384)),(1,2,3))
            net.append(True)
            return [[[.5,.5,.8]]]
        response = locate([],image,"Target",dict(threshold=.1,ratio=.5),forward)
        self.assertTrue(response["accepted"])
        self.assertEqual(response["xy"],[.5,.5])

    def test_spatially_distinct_recall(self):
        size = (3840,2160)
        rank = [(.1,.1,.7),(.11,.11,.2),(.95,.9,.1)]
        windows = regions(size,rank)
        self.assertEqual(len(windows),2)
        self.assertFalse(coverage(size,[.95,.9,.98,.93],windows[:1])["center"])
        self.assertTrue(coverage(size,[.95,.9,.98,.93],windows)["full"])

    def test_change_reuses_only_independent_patches(self):
        class Visual:
            def fast_pos_embed_interpolate(self,grid):
                return torch.zeros(4,2)
            def rot_pos_emb(self,grid):
                return torch.zeros(4,1)
            def patch_embed(self,pixels):
                return pixels*2
        cache = VisionCache(Visual(),None)
        cache.encode = lambda patches: patches+patches.sum()
        frame = Image.new("RGB",(4,1))
        first = cache.features(frame,torch.zeros(4,2),"global",True)
        self.assertIs(first,cache.features(frame,torch.zeros(4,2),"global",True))
        frame.putpixel((0,0),(1,2,3))
        pixels = torch.zeros(4,2)
        pixels[0] = 1
        changed = cache.features(frame,pixels,"global",True)
        self.assertEqual(cache.reused_patches,3)
        self.assertTrue((changed[3]!=first[3]).all())
        torch.testing.assert_close(changed,cache.features(frame,pixels,"global",False))
