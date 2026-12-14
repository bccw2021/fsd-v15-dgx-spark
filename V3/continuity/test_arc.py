"""Tests for the additional causal projection. Synthetic inputs only check mechanics."""
import unittest
import numpy as np
from .arc import surface, project
from .drift import damped
from .stable import supported

class ArcTest(unittest.TestCase):
    def setUp(self):
        self.cam=np.array([[650.,0.,223.5],[0.,650.,127.5],[0.,0.,1.]])
        self.t=np.arange(4)*.1
        self.track=dict(anchor_x=430.,box=[390.,95.,470.,149.,.9],history=[
            dict(lag=i,time_s=self.t[-i-1],dx=0,dy=0) for i in (1,2,3)])
        self.pose=np.tile(np.eye(4),(9,1,1))
        self.pose[:,0,3]=self.t[-1]*np.arange(9)/4.
        self.depth=np.full((256,448),20.,np.float32)

    def run_case(self,fn):
        return fn(self.track,self.t,[0.]*3,self.cam,self.pose,self.depth)

    def test_surface(self):
        self.assertEqual(surface(self.track,self.depth),20.)
        self.depth.fill(np.nan)
        self.assertIsNone(surface(self.track,self.depth))
        self.assertNotIn('lateral_px',self.run_case(supported))
        self.depth[:]=20.
        self.assertIsNone(surface(dict(box=[800,112,831,150,.9]),self.depth))
        self.depth[:,::2]=70.
        self.assertIsNone(surface(self.track,self.depth))

    def test_sign_magnitude_bound(self):
        np.testing.assert_allclose(self.run_case(project)['lateral_px'],-self.pose[1:,0,3]*650/20)
        x=self.run_case(damped)
        self.assertAlmostEqual(x['lateral_weight'],.5)
        self.pose[:,0,3]*=-1
        np.testing.assert_allclose(self.run_case(supported)['lateral_px'],-np.array(x['lateral_px']))
        self.pose[1:,0,3]=10
        self.assertLessEqual(abs(self.run_case(project)['lateral_px'][-1]),40.)

    def test_exit_and_short_history(self):
        self.track['history']=self.track['history'][:1]
        self.assertEqual(self.run_case(supported)['lateral_weight'],0.)
        self.track['history'].append(dict(lag=2,time_s=self.t[1],dx=0,dy=0))
        for p,yaw in zip(self.pose,np.linspace(0,.38,9)):
            p[0,2],p[2,2]=np.sin(yaw),np.cos(yaw)
        self.assertIn('fallback',self.run_case(supported))
        self.assertTrue(np.allclose(self.run_case(supported)['lateral_px'],0))
