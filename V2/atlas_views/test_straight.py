"""CPU-only checks for speed provenance, time sampling and camera orientation."""
import unittest
import numpy as np
from .geometry import cutoff_speed, path, pose16
from .inputs import default_K, observations, speed_age


class Straight(unittest.TestCase):
    def test_direction_and_timing(self):
        for n,hz in ((9,10),(61,10),(121,20)):
            p = path('straight',n,speed_mps=10.)
            np.testing.assert_array_equal(p[:, :3, :3],np.tile(np.eye(3),(n,1,1)))
            np.testing.assert_array_equal(p[:,:2,3],0)
            expected = .1*np.arange(n)/hz
            np.testing.assert_allclose(p[:,2,3],expected)
            np.testing.assert_allclose(pose16(p,default_K())[:,-1],-expected,rtol=1e-6)
        np.testing.assert_array_equal(path('straight',121,speed_mps=7.34375)[::2],
                                      path('straight',61,speed_mps=7.34375))
        np.testing.assert_array_equal(path('straight',9,speed_mps=0.),np.tile(np.eye(4),(9,1,1)))

    def test_speed(self):
        for v in (None, [],[1.,np.nan],[1.,-1.],[2.,71.],[2.]):
            with self.assertRaises(ValueError):
                cutoff_speed(dict(times=[0.,.1],speeds=v))
        with self.assertRaises(ValueError):
            path('straight',9)
        self.assertEqual(cutoff_speed(dict(times=[0.,.1],speeds=[1.,2.])),2.)

    def test_real_cutoff(self):
        for src in ('day','night','ds-tr2'):
            obs=observations(src)
            self.assertTrue(0 <= speed_age(src,obs) <= .1)
            obs['speeds'][-1]+=1.
            with self.assertRaises(ValueError):
                speed_age(src,obs)
