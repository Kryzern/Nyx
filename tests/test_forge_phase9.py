import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"forge"))
try:
    from phase9_train import spoken
    from zoom_pointer import CLOSE, ZoomPointer, around, jittered, shown
except ImportError as exc:
    raise unittest.SkipTest(f"Forge dependencies: {exc}")


class Phase9Tests(unittest.TestCase):
    def test_close_ups_stay_on_screen_and_show_the_target(self):
        rng = random.Random(4)
        for _ in range(4000):
            size = rng.choice(((1366,720),(1920,1080),(3440,1440),(3840,2160),(600,500)))
            w,h = rng.uniform(.002,.3),rng.uniform(.004,.2)
            x,y = rng.uniform(0,1-w),rng.uniform(0,1-h)
            box = (x,y,x+w,y+h)
            l,t,r,b = rect = jittered(size,box,rng)
            self.assertTrue(0<=l<r<=size[0] and 0<=t<b<=size[1],(size,rect))
            self.assertGreater(shown(rect,box,size)[1],.9,(size,box,rect))
            l,t,r,b = around(size,(x,y))
            self.assertTrue(0<=l<r<=size[0] and 0<=t<b<=size[1])
            self.assertTrue(l<=x*size[0]+1 and x*size[0]<=r+1)

    def test_places_are_far_enough_apart(self):
        points = [((.5,.5),.9,1),((.505,.5),.8,1),((.1,.1),.3,2),((.9,.9),.2,3),((.5,.9),.1,3)]
        kept = ZoomPointer.distinct(points,(3840,2160),3)
        self.assertEqual([p[0] for p in kept],[(.5,.5),(.1,.1),(.9,.9)])
        self.assertEqual(around((3840,2160),(.5,.5)),(1584,888,1584+CLOSE[0],888+CLOSE[1]))

    def test_rewording_keeps_the_name(self):
        rng = random.Random(1)
        said = [spoken("grid settings",(.9,.9,.95,.95),rng) for _ in range(300)]
        self.assertTrue(all("grid settings" in s for s in said))
        self.assertTrue(any("bottom right" in s for s in said))
        self.assertGreater(said.count("grid settings"),120)


if __name__=="__main__":
    unittest.main()
