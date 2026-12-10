from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from evaluate_miniworld_postprocess import postprocess


class PostprocessTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(17)
        self.current=rng.integers(0,256,(32,40,3),dtype=np.uint8)
        self.generated=rng.integers(0,256,(9,32,40,3),dtype=np.uint8)
    def test_alpha_one_is_exact_generated(self):
        out,active=postprocess(self.generated,self.current,alpha=1,speed_mps=10,stationary_gate=False)
        np.testing.assert_array_equal(out,self.generated); self.assertFalse(active)
    def test_alpha_zero_is_exact_current(self):
        out,active=postprocess(self.generated,self.current,alpha=0,speed_mps=10,stationary_gate=False)
        np.testing.assert_array_equal(out,np.repeat(self.current[None],9,axis=0)); self.assertFalse(active)
    def test_convex_blend_rounding(self):
        gen=np.full_like(self.generated,10); current=np.full_like(self.current,1)
        out,_=postprocess(gen,current,alpha=.5,speed_mps=1,stationary_gate=False)
        self.assertTrue(np.all(out==6))
    def test_gate_uses_inclusive_fixed_threshold(self):
        for speed,expected in ((0,True),(.1,True),(.100001,False)):
            out,active=postprocess(self.generated,self.current,alpha=1,speed_mps=speed,stationary_gate=True)
            self.assertEqual(active,expected)
            np.testing.assert_array_equal(out,np.repeat(self.current[None],9,axis=0) if expected else self.generated)
    def test_disabled_gate_does_not_substitute(self):
        out,active=postprocess(self.generated,self.current,alpha=1,speed_mps=0,stationary_gate=False)
        np.testing.assert_array_equal(out,self.generated); self.assertFalse(active)
    def test_invalid_inputs_rejected(self):
        for alpha,speed in ((-1,1),(2,1),(np.nan,1),(.5,-1),(.5,71)):
            with self.assertRaises(ValueError): postprocess(self.generated,self.current,alpha=alpha,speed_mps=speed,stationary_gate=False)
    def test_inputs_not_mutated(self):
        a,b=self.generated.copy(),self.current.copy()
        postprocess(self.generated,self.current,alpha=.25,speed_mps=1,stationary_gate=True)
        np.testing.assert_array_equal(a,self.generated);np.testing.assert_array_equal(b,self.current)


if __name__=="__main__": unittest.main()
