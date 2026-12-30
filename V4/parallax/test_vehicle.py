"""Synthetic geometry tests. They are excluded from every quality and timing report."""
import unittest
import numpy as np
from .vehicle import estimate, project


class TestActor(unittest.TestCase):
    def setUp(self):
        self.K=np.array([[650.,0,223.5],[0,650.,127.5],[0,0,1.]])
        self.pose=np.tile(np.eye(4),(9,1,1))
        self.pose[:,2,3]=np.arange(9)*2.5
        self.point=np.array([-13.,-1.,65.])
        self.track=dict(box=[82.,110.,105.,125.],flow=[[18.,0],[12.,0],[6.,0]],
                        count=3,spread=[1.,1.,1.],scale=[1.,1.,1.])
        self.obs=dict(times=[0.,.1,.2,.3],background=[[0.,0.]]*3,sky_count=20)
        self.z=np.full((256,448),65.)

    def test_relative_depth(self):
        # The same speed as the camera has zero displacement.
        centre=self.K@self.point
        uv,s=project(self.K,self.pose,self.point,np.array([0.,0.,25.]),0.,0.)
        np.testing.assert_allclose(uv,np.tile(centre[:2]/centre[2],(8,1)))
        np.testing.assert_allclose(s,1.)
        incoming=project(self.K,self.pose,self.point,np.array([0.,0.,-10.]),0.,0.)
        self.assertTrue(np.all(np.diff(incoming[0][:,0])<0.))
        self.assertAlmostEqual(incoming[1][-1],65./37.)

    def test_rotation_and_invalid_depth(self):
        alpha=.12
        c,s=np.cos(alpha),np.sin(alpha)
        self.pose[-1,:3,:3]=[[c,0,s],[0,1,0],[-s,0,c]]
        uv,_=project(self.K,self.pose,self.point,np.zeros(3),0.,0.)
        # Independent world-to-camera homogeneous transform.
        pos=np.linalg.solve(self.pose[-1],np.r_[self.point,1])
        xy=self.K@pos[:3]
        np.testing.assert_allclose(uv[-1],xy[:2]/xy[2])
        self.assertIsNone(project(self.K,self.pose,self.point,np.array([0,0,-80.]),0.,0.))

    def test_only_credible_approach(self):
        def fit(track):
            return estimate(track,self.z,self.K,self.pose,self.obs,25.,'edge')
        valid=fit(self.track)
        self.assertEqual(valid['kind'],'oncoming')
        self.assertLess(valid['velocity_mps'][2],0)
        mirror=fit(dict(self.track,box=[342.,110.,365.,125.],flow=[[-18.,0],[-12.,0],[-6.,0]]))
        np.testing.assert_allclose(np.array(mirror['future_px'])[:,0]+np.array(valid['future_px'])[:,0],447.)
        self.assertIsNone(fit(dict(self.track,count=1)))
        self.assertIsNone(fit(dict(self.track,flow=[[18.,0],[-1.,0],[2.,0]])))
        self.z.fill(np.nan)
        self.assertIsNone(fit(self.track))
