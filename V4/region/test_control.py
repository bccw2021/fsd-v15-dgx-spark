"""Numerical safety checks. Synthetic tensors do not measure quality."""
import unittest
import torch
from .control import RegionControl,advance,stats,LIMITS
from V3.vendor.flow_match import FlowMatchScheduler

class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)
        self.net=RegionControl()
        self.geo=torch.zeros(2,52,16,28)
        self.vis=torch.randn(2,384,16,28)
        self.m={k:torch.zeros(8,256,448,dtype=torch.bool) for k in ('outside','retrieved','void')}
        self.z=torch.randn(1,16,3,32,56,dtype=torch.bfloat16)
        self.x=self.z.roll(5,-1)
        self.v=self.x*.25
        self.s=FlowMatchScheduler(shift=5,sigma_min=0.,extra_one_step=True)
        self.s.set_timesteps(4,shift=5)

    def context(self):
        return self.net.condition(self.vis,self.geo,self.m)

    def test_empty_history(self):
        self.m['void'].fill_(True)
        self.m['outside'].fill_(True)
        for i in [2,3]:
            out,row=advance(self.net,self.context(),self.z,self.x,self.v,self.s,i)
            self.assertEqual(stats(row)['changed'],0)
            self.assertTrue(torch.equal(out,self.s.step(self.v,self.s.timesteps[i],self.x)))

    def test_equal_estimate_and_early_stage(self):
        with self.assertRaises(ValueError):
            advance(self.net,self.context(),self.z,self.x,self.v,self.s,1)
        out,row=advance(self.net,self.context(),self.z,self.z,torch.zeros_like(self.z),self.s,3)
        self.assertTrue(torch.equal(out,self.z))
        self.assertFalse(row[1].any())

    def test_unseen_column_and_gradients(self):
        self.m['void'][...,:8]=True
        self.m['outside'][...,:40]=True
        initial=self.z.clone()
        ctx=self.context()
        original=self.x
        for phase,i in enumerate((2,3)):
            changed,(delta,gate,allowed)=advance(self.net,ctx,self.z,original,self.v,self.s,i)
            baseline=self.s.step(self.v,self.s.timesteps[i],original)
            self.assertTrue(torch.equal(changed[:,:,:1],baseline[:,:,:1]))
            self.assertTrue(torch.equal(changed[...,0],baseline[...,0]))
            self.assertTrue(torch.equal(self.z,initial))
            self.assertLessEqual(float(gate.detach().max()),LIMITS[phase]+1e-6)
            self.assertFalse(allowed[...,0].any())
            self.assertFalse(delta.masked_select(~allowed).any())
            self.assertTrue(allowed.any())
            original=changed
        original.float().square().mean().backward()
        for h in self.net.heads:
            self.assertTrue(torch.isfinite(h.weight.grad).all() and h.weight.grad.norm()>0)

if __name__=='__main__':unittest.main()
