"""Sign conventions, anchor selection and checks on observed-only synthetic inputs."""
import unittest
import torch
import numpy as np
from . import split,refine,stabilize,observe


class TestMotion(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.k=np.array([[650.,0,223.5],[0,650.,127.5],[0,0,1]])
        self.p=np.repeat(np.eye(4)[None],9,axis=0)
        self.p[:,2,3]=np.arange(9)*3.
        self.obs=dict(times=[0.,.1,.2,.3],sky_count=30,scatter=[[1.,.1]]*3,
                      background=[[-5.,2.],[-3.,1.],[-2.,1.]],objects=[])

    def yaw(self,angle):
        t=np.linspace(0,np.deg2rad(angle),9)
        self.p[:,0,0]=self.p[:,2,2]=np.cos(t)
        self.p[:,0,2]=np.sin(t)
        self.p[:,2,0]=-np.sin(t)

    def field(self,dx):
        grid=torch.zeros((8,256,448,2))
        valid=torch.ones((8,256,448),dtype=torch.bool)
        motion=np.full((256,448,2),dx,np.float32)
        return split.correct('split',grid,valid,grid,self.k,self.p,motion,None,None,self.obs,{})[0]

    def test_signed_camera_and_residual(self):
        self.yaw(-3.)
        grid=self.field(-5.)
        sample=(float(grid[-1,100,210,0])+1)*224-.5
        self.assertAlmostEqual(sample,210+650*np.tan(np.deg2rad(-3)),places=4)
        moved=self.field(-2.)
        self.assertAlmostEqual(float(moved[-1,100,210,0]-grid[-1,100,210,0])*224,8.,places=4)
        self.assertAlmostEqual((float(grid[-1,100,210,1])+1)*128-.5,100+2*.8/.3,places=4)
        self.yaw(+3.)
        self.obs['background'][0][0]=5.
        self.assertAlmostEqual((float(self.field(5.)[-1,100,210,0])+1)*224-.5,210+650*np.tan(np.deg2rad(3)),places=4)

    def test_no_support_and_deceleration(self):
        self.yaw(-3.)
        self.obs['sky_count']=0
        self.assertFalse(split.params(self.k,self.p,self.obs)[0])
        self.obs['sky_count']=30
        self.obs['background'][0][0]=-15.
        self.assertFalse(split.params(self.k,self.p,self.obs)[0])
        self.assertTrue(torch.equal(self.field(2.),torch.zeros(8,256,448,2)))

    def test_track_and_size(self):
        pts=np.array([[0.,0],[10,0],[0,10],[10,10],[6,6]])
        self.assertAlmostEqual(observe.scale_fit(pts,1.05*pts+212),1.05)
        self.assertEqual(observe.scale_fit(pts[:3],pts[:3]),1.)
        a=np.array([.3,.2,.1])
        f=dict(flow=a[:,None]*[4.,1.],scale=np.exp(-.6*a))
        v,rate,err=refine.local_model(f,a)
        np.testing.assert_allclose(v,[1.2,.3])
        self.assertLess(err,1.e-6)
        self.assertEqual(rate,-.055)

    def test_black_history_no_motion_invented(self):
        result=observe.observations(np.zeros((4,256,832,3),dtype=np.uint8),[])
        self.assertEqual(result['sky_count'],0)
        self.assertEqual(result['tracked'],0)
        self.assertFalse(result['objects'])

    def test_bad_history_rejected(self):
        with self.assertRaises(AssertionError):
            observe.observations(np.zeros((5,256,832,3),dtype=np.uint8),[])


if __name__=='__main__':
    unittest.main()
