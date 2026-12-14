import unittest
import torch
from .adapter import RegionRank,side_rays

class LowRankTest(unittest.TestCase):
    def test_mask_and_gradient(self):
        torch.manual_seed(8)
        net=RegionRank()
        base=torch.randn(1,1536,3,2,2)
        flags=torch.randn(1,3,2,2,6)
        gate=torch.ones(1,3,2,2,1)
        gate[:,0]=0
        y=net(base,flags,gate)
        self.assertTrue(torch.equal(y,base))
        y.square().mean().backward()
        self.assertGreater(float(net.up.weight.grad.norm()),0.)
        with torch.no_grad(): net.up.weight.add_(net.up.weight.grad.sign())
        after=net(base,flags,gate)
        self.assertTrue(torch.equal(after[:,:,0],base[:,:,0]))
        self.assertGreater(float((after-base).abs().max().detach()),.01)
        self.assertLess(float((after-base).abs().max().detach()),.20001)
        self.assertIsNone(base.grad)

    def test_direction_order(self):
        q=torch.zeros(1,24,3,256,448)
        q[:,20:24]=1
        q[:,12,1,:,-8:]=.8
        q[:,15,2,:,:3]=-.8
        r=side_rays(q)
        self.assertEqual(list(r.sum((1,2)).numpy()),[2048,0,0,0,0,0,0,768])
