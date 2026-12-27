"""Shape and invariance checks only. Synthetic tensors carry no quality claims."""
import unittest
import numpy as np
import torch
from .target import integrate
from .guidance import footprint,guide
from .refine import texture
from V3.memory.gate import Gate


class TargetTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        self.net=Gate().eval()
        self.d=dict(pose=torch.eye(4,dtype=torch.float64).repeat(9,1,1),
               z=torch.randn((1,16,3,32,56),dtype=torch.bfloat16),
               pred=torch.randn((1,16,3,32,56),dtype=torch.bfloat16),
               residual=torch.zeros(1,16,2,32,56),
               visibility=torch.ones(1,1,2,32,56),void=torch.ones(8,256,448,dtype=torch.bool),
               area=torch.zeros(2,1,32,56),arrivals=False,fx=650.,corners=120)

    def turn(self):
        a=torch.linspace(0,.35,9,dtype=torch.float64)
        pose=self.d['pose']
        pose[:,0,0]=pose[:,2,2]=a.cos()
        pose[:,0,2]=a.sin()
        pose[:,2,0]=-a.sin()

    def forward_case(self,d):
        before={k:v.clone() for k,v in d.items() if torch.is_tensor(v)}
        z,w,obj=integrate(self.net,d,'adaptive')
        self.assertTrue(all(torch.equal(t,d[k]) for k,t in before.items()))
        self.assertTrue(torch.equal(z[:,:,:1],before['pred'][:,:,:1]))
        self.assertEqual(z.shape,before['z'].shape)
        self.assertTrue(torch.isfinite(z).all())
        self.assertTrue((w>=0).all() and (w<=1).all())
        return z,w,obj

    def test_no_pan_is_identity(self):
        y,*_=self.forward_case(self.d)
        self.assertTrue(torch.equal(y,self.d['pred']))

    def test_dynamic_support_overrides_static_missing(self):
        self.turn()
        self.d['area'][1,0,7,9]=1
        a,w,m=self.forward_case(self.d)
        self.assertGreater(w[1,0,7,9].item(),.96)
        self.assertEqual(m[0].sum(),0)
        self.assertEqual(m[1,0,7,9],1)
        self.assertEqual(m[1,0,7,13],0)
        self.d['residual'].fill_(.44)
        b,_,_=self.forward_case(self.d)
        self.assertTrue(torch.equal(a[:,:,2,7,9],b[:,:,2,7,9]))
        self.assertFalse(torch.equal(a,b))

    def test_empty_corner_frame(self):
        self.assertEqual(texture(np.zeros((256,448,3),np.uint8)),0)
        with self.assertRaises(ValueError):texture(np.zeros((9,256,448,3),np.uint8))

    def test_route_changes_from_input(self):
        self.turn()
        for n,expected in [(69,'detail'),(70,'balance')]:
            self.d['corners']=n
            self.forward_case(self.d)
            self.assertEqual(self.d['route'],expected)

    def test_mirror_symmetric_support(self):
        self.turn()
        m=torch.rand_like(self.d['area'])
        self.assertTrue(torch.allclose(footprint(m).flip(-1),footprint(m.flip(-1))))
        self.forward_case(self.d)
        gain=self.d['gain']
        self.d['pose'][:,0,2].neg_()
        self.d['pose'][:,2,0].neg_()
        self.forward_case(self.d)
        self.assertEqual(gain,self.d['gain'])

    def test_unsupported_mode(self):
        with self.assertRaises(ValueError):integrate(self.net,self.d,'unknown')

    def test_foreground_only_mask(self):
        self.turn()
        z,_,_=guide(self.net,self.d['z'],self.d['pred'],self.d['area'],self.d['pose'],self.d['void'],'object')
        self.assertTrue(torch.equal(z,self.d['pred']))

if __name__=='__main__':unittest.main()
