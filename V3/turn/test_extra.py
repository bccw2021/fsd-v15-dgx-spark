"""Regression tests for observed sensor support, independent bilinear lookup and identity masks."""
import unittest
import numpy as np
import torch
from .extra import fill,diffuse
from .verify import bilinear

class Observed(unittest.TestCase):
    def test_between_rows(self):
        rng=np.random.default_rng(17)
        frame=rng.integers(0,256,(608,832,3),dtype=np.uint8)
        raw=torch.zeros(8,3,256,448)
        # The upper sample is outside the 256-row crop but inside the actual sensor.
        grid=torch.zeros(8,256,448,2)
        grid[:,0,0,1]=-1.32
        grid[:,0,1,0]=2.22
        missing=torch.zeros(8,256,448,dtype=torch.bool)
        missing[:,0,:2]=True
        out,add=fill(raw,missing,grid,frame)
        self.assertEqual(int(add.sum()),8)
        target=grid[:,0,0].numpy()*[224,128]+[415.5,303.5]
        expected=bilinear(frame,target)
        np.testing.assert_allclose((out[:,:,0,0].numpy()+1)*127.5,expected,atol=.02)
        self.assertTrue(torch.equal(out[:,:,1:],raw[:,:,1:]))
        self.assertFalse(add[:,0,1].any())

    def test_no_data_does_not_generate_support(self):
        rgb=torch.full((8,3,256,448),.31)
        hole=torch.ones(8,256,448,dtype=torch.bool)
        self.assertTrue(torch.equal(rgb,diffuse(hole,rgb)))
        self.assertTrue(torch.equal(rgb,diffuse(~hole,rgb)))

    def test_ramp(self):
        im=np.arange(12).reshape(3,4,1)
        result=bilinear(im,np.array([[.2,1.5],[9.,-5.],[1.,1.]]))
        np.testing.assert_allclose(result[:,0],[6.2,3.,5.])
