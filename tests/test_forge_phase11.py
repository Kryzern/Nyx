import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"forge"))
try:
    from late_pointer import LatePointer
    from phase11_careful import choose
    from phase11_data import UNSEEN, SHARES, app
except ImportError as exc:
    raise unittest.SkipTest(f"Forge dependencies: {exc}")


class Phase11Tests(unittest.TestCase):
    def test_careful_mode_only_moves_unsure_clicks(self):
        h = dict(size=[1000,1000],points=[[.5,.5],None,[.9,.9]],logp=[-3.,-1.,-2.])
        t = dict(xy=[.1,.1],trust=.8)
        self.assertEqual(choose(t,h,.5,30),([.1,.1],False))          # Sure: Holo is not asked
        self.assertEqual(choose(dict(t,trust=.2),h,.5,30),([.9,.9],True))
        near = dict(h,points=[[.5,.5],None,[.11,.1]])
        self.assertEqual(choose(dict(t,trust=.2),near,.5,30),([.1,.1],True))     # Holo agrees
        self.assertEqual(choose(dict(t,trust=.2),dict(h,points=[None]*3),.5,30),([.1,.1],True))

    def test_only_close_ups_use_the_second_look_modules(self):
        class Net:
            probes,spatial = "p","s"
        p = object.__new__(LatePointer)
        p.net,p.new,p.late = Net(),"n",dict(new="N",probes="P",spatial="S")
        with p._stage():
            self.assertEqual((p.new,p.net.probes,p.net.spatial),("n","p","s"))
        p.near = True
        with self.assertRaises(RuntimeError):
            with p._stage():
                self.assertEqual((p.new,p.net.probes,p.net.spatial),("N","P","S"))
                raise RuntimeError
        self.assertEqual((p.new,p.net.probes,p.net.spatial),("n","p","s"))

    def test_mix(self):
        self.assertAlmostEqual(sum(SHARES.values()),1)
        self.assertEqual(app("GIMP\\a b_scene1.jpg"),"GIMP")
        self.assertIn("GIMP",UNSEEN)


if __name__=="__main__":
    unittest.main()
