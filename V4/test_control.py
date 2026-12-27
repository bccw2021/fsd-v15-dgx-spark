"""Contract tests. Synthetic inputs check tensor layout and gradients only."""
import unittest
import torch
from torch import nn
from .control import ControlledCamera,LocalControl,features,BOUND,VISUAL,GEOMETRY
from V3.turn.adapter import Camera

class Base(nn.Module):
    def __init__(self):
        super().__init__()
        self.scalar=nn.Parameter(torch.zeros(()))
    def forward(self,controls):
        return self.scalar.expand(1,1536,6,16,28).contiguous()

class ControlTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(2)
        self.visual=torch.randn(2,VISUAL,16,28)
        self.geom=torch.randn(2,GEOMETRY,16,28)
    def test_frozen_source_and_current(self):
        frozen=Camera(Base()).eval().requires_grad_(False)  # worker freezes legacy adapter before wrapping
        cam=ControlledCamera(frozen)
        controls=torch.zeros(1,24,6,256,448)
        with self.assertRaises(RuntimeError):cam(controls)
        cam.regions=tuple(torch.zeros(8,256,448,dtype=torch.bool) for _ in range(4))
        cam.payload=(self.visual,self.geom)
        no_op=cam(controls)
        self.assertEqual(int(no_op.count_nonzero()),0)
        with torch.no_grad():cam.extra.expand.weight.normal_()
        active=cam(controls)
        self.assertTrue(torch.equal(active[:,:,:1],no_op[:,:,:1]))
        self.assertTrue(torch.equal(active[:,:,3:],no_op[:,:,3:]))
        self.assertGreater(int(active[:,:,1:3].count_nonzero()),0)
        self.assertLessEqual(float(active.detach().abs().max()),BOUND+1e-6)
        self.assertFalse(any(p.requires_grad for p in cam.rank.parameters()))
    def test_learnable(self):
        m=LocalControl()
        self.assertEqual(sum(v.numel() for v in m.parameters()),63553)
        delta,_=m(self.visual,self.geom)
        delta.mean().backward()
        self.assertGreater(float(m.expand.weight.grad.abs().sum()),0)
        opt=torch.optim.AdamW(m.parameters(),lr=.0005)
        opt.step()
        opt.zero_grad(set_to_none=True)
        residual,_=m(self.visual,self.geom)
        residual.square().mean().backward()
        for p in (m.visual.weight,m.geometry.weight,m.gate.weight,m.local.weight):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(float(p.grad.abs().sum()),0)
        other=self.visual.clone()
        other[0].neg_()
        self.assertTrue(torch.equal(residual[1],m(other,self.geom)[0][1]))
    def test_visibility_and_time(self):
        depth=torch.full((256,448),float('nan'))
        poses=torch.eye(4).repeat(9,1,1)
        grid=torch.zeros(8,256,448,2)
        valid=torch.ones(8,256,448,dtype=torch.bool)
        valid[4:]=False
        masks={k:torch.zeros_like(valid) for k in ('outside','current','retrieved','void')}
        f,g=features(self.visual[:1],depth,poses,grid,valid.float(),valid,masks)
        self.assertEqual(tuple(g.shape),(2,52,16,28))
        self.assertTrue(torch.isfinite(g).all())
        self.assertEqual(int(f[1].count_nonzero()),0)
        self.assertGreater(int(f[0].count_nonzero()),0)
        self.assertEqual(g[0,-1,0,0].item(),.5)
        self.assertEqual(g[1,-1,0,0].item(),1.)

if __name__=='__main__':unittest.main()
