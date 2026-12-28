"""Run inside the same offline inference image. Synthetic inputs test contracts only."""
import unittest
from pathlib import Path
import numpy as np
import torch
from importlib.util import find_spec

MODEL_ENV = find_spec('safetensors') is not None and Path('/work/.venvs/depth').is_dir()
if MODEL_ENV:
    from .adjust import sampling
    from .surface import active, project
    from .soft import bounded
    from .ablation.experiment import protect


@unittest.skipUnless(MODEL_ENV, "run in the pinned V4 inference container")
class TestCausal(unittest.TestCase):
    def setUp(self):
        self.g = torch.zeros(8,256,448,2)
        self.k = np.array([[651.,0.,223.5],[0.,651.,127.5],[0.,0.,1.]])
        self.pose = np.repeat(np.eye(4)[None],9,axis=0)
        self.fl = np.zeros((256,448,2),dtype=np.float32)

    def test_signed_displacement_and_fallback(self):
        self.fl[...,0] = 3.
        self.fl[30,:,1] = -300.
        loc,ok = sampling(self.g,self.k,self.pose,self.fl,.5)
        self.assertFalse(ok[:,30].any())
        self.assertTrue((loc[:,30]==self.g[:,30]).all())
        x = (loc[:,100,200,0]+1)*224-.5
        torch.testing.assert_close(x,200.+torch.arange(1,9)*.5,rtol=0,atol=1.e-4)

    def test_road_and_car_support(self):
        car = np.zeros((256,448),dtype=np.float32)
        car[164,231]=1.
        h = np.array([[1.,0.,-2.],[0.,1.,0.],[0.,0.,1.]])
        uv,_ = project(self.g,self.k,self.pose,self.fl,car,h)
        u = (uv[...,0]+1)*224-.5
        self.assertAlmostEqual(float(u[0,164,230]),228.,places=4)
        self.assertAlmostEqual(float(u[0,164,231]),231.,places=4)
        self.assertAlmostEqual(float(u[-1,164,230]),230.,places=4)

    def test_bounds(self):
        self.assertFalse(active(-5.01,19.))
        self.assertFalse(active(0.,.249))
        self.assertTrue(active(5.,.251))
        v = bounded(torch.tensor(.9),torch.tensor([0.,50.,100.,0.]),torch.tensor([90,90,90,20]))
        torch.testing.assert_close(v,torch.tensor([.9,.7,.5,0.]))

    def test_first_latent_unchanged(self):
        x=torch.ones(1,16,3,2,2)
        z=5*x
        y=protect(x,z,.75)
        self.assertTrue((y[:,:,0]==1).all() and (y[:,:,1:]==4).all())
        with self.assertRaises(ValueError):
            protect(x,z,1.)


if __name__=='__main__':
    unittest.main()
