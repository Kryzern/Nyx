"""Phase 8 geometry, parsing and pixel-parity checks; no model weights or desktop access."""
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"forge"))

READY = all(find_spec(p) for p in ("torch","transformers","numpy","PIL"))
if READY:
    import torch
    READY = torch.cuda.is_available()
if READY:
    import numpy as np
    from PIL import Image
    from fast_view import patches, resize, upload
    from phase8_base import fit, hit, parse, subset, unmasked
    from tile_pointer import layout, spans


@unittest.skipUnless(READY,"Requires the Forge CUDA environment")
class Phase8Tests(unittest.TestCase):
    def test_tiles_cover_every_pixel_and_stay_inside(self):
        for size in ((3840,2160),(3440,1440),(1920,1080),(2560,1440),(1345,769)):
            for tile in ((1344,768),(896,512),(672,384)):
                rects = layout(size,tile)
                self.assertEqual(rects[0],(0,0,*size))
                seen = np.zeros((size[1],size[0]),bool)
                for l,t,r,b in rects[1:]:
                    self.assertEqual((r-l,b-t),tile)
                    self.assertTrue(0<=l and 0<=t and r<=size[0] and b<=size[1])
                    seen[t:b,l:r] = True
                self.assertTrue(seen.all())

    def test_tiles_overlap(self):
        starts = spans(3840,1344,64)
        self.assertTrue(all(a+1344-b>=64 for a,b in zip(starts,starts[1:])))
        self.assertEqual(layout((1280,720),(1344,768)),[(0,0,1280,720)])

    def test_gpu_resize_matches_pillow(self):
        rng = np.random.default_rng(3)
        image = Image.fromarray(rng.integers(0,256,(1080,1920,3),dtype=np.uint8))
        screen = upload(image)
        for rect in (None,(100,50,772,434),(1248,696,1920,1080)):
            source = image if rect is None else image.crop(rect)
            expected = np.asarray(source.resize((1344,768),Image.Resampling.LANCZOS)).astype(int)
            actual = resize(screen,(1344,768),rect).permute(1,2,0).cpu().numpy().astype(int)
            self.assertLessEqual(abs(actual-expected).max(),1)
            self.assertLess((actual!=expected).mean(),.001)

    def test_patch_order_follows_the_merger(self):
        view = torch.zeros(1,3,64,64,dtype=torch.uint8,device="cuda")
        view[:,:,16:32,0:16] = 255          # second row of the first merged cell
        rows = patches(view)
        self.assertEqual(tuple(rows.shape),(16,1536))
        self.assertEqual((rows.amax(-1)>0).nonzero().flatten().tolist(),[2])

    def test_unmasked_attention_is_causal(self):
        class Module:
            num_key_value_groups = 2
        torch.manual_seed(1)
        q = torch.randn(1,4,9,8,device="cuda")
        k,v = (torch.randn(1,2,9,8,device="cuda") for _ in range(2))
        full = unmasked(Module,q,k,v,None,scaling=8**-.5)[0]
        part = unmasked(Module,q[:,:,:5],k[:,:,:5],v[:,:,:5],None,scaling=8**-.5)[0]
        torch.testing.assert_close(full[:,:5],part,atol=1e-5,rtol=1e-4)
        with self.assertRaises(ValueError):
            unmasked(Module,q[:,:,:3],k,v,None)

    def test_reply_parsing_and_scoring(self):
        self.assertEqual(parse('546,"y":790}'),[.546,.79])
        self.assertEqual(parse('5, "y": 1000}'),[.005,1.])
        for bad in ('1200,"y":5}','"x"','12}',''):
            self.assertIsNone(parse(bad))
        self.assertFalse(hit(None,(0,0,1,1)))
        self.assertFalse(hit([.5,.5],(0,0,.5,1)))

    def test_budget_never_enlarges(self):
        self.assertEqual(fit((1920,1080),16777216),(1920,1088))
        w,h = fit((3840,2160),1344*768)
        self.assertTrue(w%32==h%32==0 and w<=1376 and h<=800)
        rows = [dict(id=str(i)) for i in range(100)]
        self.assertEqual(subset(rows,5),subset(rows,5))


if __name__=="__main__":
    unittest.main()
