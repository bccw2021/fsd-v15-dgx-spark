"""Public interface tests. No real-world score is computed on these arrays."""
import unittest
import numpy as np
import torch
from V2.atlas_views.geometry import path
from V2.atlas_views.inputs import default_K
from .align import align_view, LongResidual
from .decide import decide,CASES


class Alignment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads()
        torch.set_num_threads(2)
        cls.K=default_K()
        cls.F=torch.arange(28,dtype=torch.float32)[None,None,None,:].expand(1,384,16,28)
    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)
    def test_identity(self):
        poses=np.repeat(np.eye(4)[None],61,axis=0)
        x,m=align_view(self.F,poses,self.K)
        torch.testing.assert_close(x,self.F[:,None].expand_as(x),rtol=0,atol=3e-6)
        self.assertTrue((m==1).all())
    def test_orientation_and_occlusion(self):
        a,m=align_view(self.F,path('pan_left',61),self.K)
        b,n=align_view(self.F,path('pan_right',61),self.K)
        torch.testing.assert_close(m,n.flip(-1))
        self.assertTrue((a.masked_select((m==0).expand_as(a))==0).all())
        self.assertTrue((m[:,-1,:,:,:10]==0).all())
        self.assertTrue((n[:,-1,:,:,-10:]==0).all())
        self.assertLess(a[0,1,0,8,14].item(),14)
        self.assertGreater(b[0,1,0,8,14].item(),14)
        self.assertTrue(((m>0)&(m<1)).any())
        # A linear horizontal ramp admits a closed-form ray check.
        x=(14*16+7.5-self.K[0,2])/self.K[0,0]
        theta=np.deg2rad(np.arange(1,5)*.5)
        expected=(np.tan(np.arctan(x)+theta)*self.K[0,0]+self.K[0,2]-7.5)/16
        self.assertAlmostEqual(float(b[0,1,0,8,14]),expected.mean(),places=5)
    def test_translation_rejected(self):
        with self.assertRaises(ValueError):
            align_view(self.F,path('orbit_left',61),self.K)
    def test_zero_start_and_gradient(self):
        m=LongResidual(24)
        y=torch.ones(1,3,1172,2,3)
        y[:,0,1107]=0
        o=m(y)
        self.assertEqual(float(o.detach().abs().sum()),0)
        o.sum().backward()
        self.assertTrue(torch.isfinite(m.proj[-1].weight.grad).all())
        self.assertGreater(m.proj[-1].weight.grad.abs().sum().item(),0)
        with torch.no_grad(): m.proj[-1].bias.fill_(1.)
        out=m(y)
        self.assertTrue((out[:,:6]==0).all() and (out[:,6:]==1).all())
    def test_locked_selection(self):
        data={k:{a:{'gate':{'pass':p},'static_overlap':{'mean':e}} for a,p,e in
                [('both',True,4.),('no_pan',True,4.),('outside',False,1.)]} for k in CASES}
        self.assertEqual(decide(data)['choice'],'no_pan')
        with self.assertRaises(ValueError):decide({})
if __name__=='__main__':unittest.main()
