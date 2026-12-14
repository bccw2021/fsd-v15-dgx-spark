import unittest
from types import SimpleNamespace
import torch
import numpy as np
from .layers import transfer, weights, conditioned
from .objects import offsets, appearance, retain
from .source import visibility, restrict
from V3.bridge import refine
from V3.memory.gate import apply, Gate


class TestVisibility(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(2)

    def test_no_visual_residual_outside_support(self):
        x=torch.randn(2,32,56,417)
        z=torch.randn(1,16,3,32,56)
        w=torch.randn(417,16)
        x[...,400:408]=0
        out=restrict(z,x,w,visibility(x))
        self.assertTrue(torch.equal(out,z))
        x[...,400:408]=1
        out=restrict(z,x,w,visibility(x))
        self.assertTrue(torch.equal(out,refine(z,x,w)))
        x[0,0,0,400:404]=.4
        x[0,0,0,404:408]=torch.tensor([0.,0.,1.,1.])
        self.assertAlmostEqual(float(visibility(x)[0,0,0,0,0]),.2)

    def test_bounded_observation_model(self):
        t=np.arange(0,9)/10
        self.assertTrue(np.all((-np.expm1(-t)<=offsets(1,t))&(offsets(1,t)<=t)))
        np.testing.assert_allclose(offsets(3.,t),-offsets(-3.,t))
        self.assertEqual(offsets(1,0),0)

    def test_occluded_pixels_not_in_memory(self):
        x=torch.zeros(2,3,256,832)
        box=[780.,100.,832.,150.,.8]
        x[0,:,101:150,816:831]=.01
        x[0,:,110:121,819:822]=.9
        ref,meta=appearance(x,box,dict(dx=32,dy=0),415.5)
        self.assertGreater(meta['supported'],0)
        self.assertTrue(torch.equal(ref[:,:,800:],x[-1,:,:,800:]))
        self.assertTrue(torch.equal(ref[:,115,788],x[-1,:,115,788]))
        self.assertGreater(float(ref[:,131,788].mean()),0)
        self.assertEqual(len(meta['history']),1)

    def test_gate_preserves_cutoff_and_nonvehicle_sites(self):
        z=torch.randn(1,16,3,32,56)
        p=torch.randn_like(z)
        a=np.tile(np.eye(4),(9,1,1))
        a[-1,0,2]=.6
        g,alpha=apply(Gate(),z,p,torch.zeros(8,256,448),a)
        mask=torch.zeros_like(alpha)
        y,w=retain(p,z,alpha,mask)
        self.assertTrue(torch.equal(g,y))
        mask[0,0,3:5,5:7]=1
        y,w=retain(p,z,alpha,mask)
        self.assertTrue(torch.equal(y[:,:,:1],p[:,:,:1]))
        self.assertTrue(torch.equal(w[mask==0],alpha[mask==0]))
        self.assertTrue((w[mask==1]==.97).all())

    def test_source_and_context_immutable(self):
        mask=torch.zeros(2,1,32,56)
        mask[1,0,6:14,12:24]=.75
        w=weights(mask)
        x=torch.randn(1,2*3*16*28,32)
        y,stats=transfer(x,w)
        a,b=x.chunk(2,1)
        c,d=y.chunk(2,1)
        self.assertTrue(torch.equal(b,d))
        self.assertTrue(torch.equal(c[w.squeeze(-1)==0],a[w.squeeze(-1)==0]))
        self.assertTrue(torch.equal(a[:,:16*28],c[:,:16*28]))
        self.assertEqual(int(stats[0]),24)
        self.assertLessEqual(float(stats[2]),.076)
        with self.assertRaises(ValueError):transfer(x[:,:-1],w)
        with self.assertRaises(ValueError):weights(mask+torch.nan)

    def test_hook_removed_on_failure(self):
        dit=SimpleNamespace(blocks=[torch.nn.Identity() for _ in range(30)])
        with self.assertRaisesRegex(RuntimeError,'failure'):
            with conditioned(dit,torch.ones(2,1,32,56),{}):
                raise RuntimeError('failure')
        self.assertFalse(any(b._forward_hooks for b in dit.blocks))

if __name__=='__main__':unittest.main()
