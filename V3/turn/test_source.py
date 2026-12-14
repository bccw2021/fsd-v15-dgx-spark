"""Synthetic supports check geometry and exclusion, never benchmark accuracy."""
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from V3.turn.source import proposal
from V3.turn.retrieve import project,lookup,observe


class TestSupport(unittest.TestCase):
    def test_border_values_do_not_repeat(self):
        im=torch.zeros(4,3,256,832)
        im[:,:,:,0]=1
        im[:,:,:,-1]=-1
        x=torch.zeros(8,2,3,2)
        x[:,:,0,0]=2.
        x[:,:,1,0]=-2.
        rgb,m=proposal(im,x)
        self.assertTrue(m[:,:,:2].all() and not m[:,:,2].any())
        self.assertEqual(float(rgb.abs().max()),0)

    def test_signed_geometry(self):
        k=torch.tensor([[650,0,415.5],[0,650,127.5],[0,0,1.]])
        x=torch.tensor([[0,0,3],[1,0,3],[-1,0,3],[4,0,3],[0,0,-3.]])
        uv,ok=project(k,x)
        self.assertEqual(ok.tolist(),[True,True,True,False,False])
        self.assertAlmostEqual(float(uv[1,0]),-float(uv[2,0]),places=5)

    def test_lookup_and_no_future(self):
        class TestEncoder:
            def reset(self,name):self.end=-1.
            def step(self,frame,t,*args):
                assert self.end<t<=0.
                self.end=t
                return dict(features=torch.ones(384,16,52),depth_m=torch.full((256,832),20.))
        wide=torch.zeros(4,3,256,832)
        pose=np.tile(np.eye(4),(9,1,1))
        rgb=np.zeros((4,256,832,3),dtype=np.uint8)
        shot=SimpleNamespace(K=np.array([[650,0,223.5],[0,650,127.5],[0,0,1.]]),
             history_wide_rgb=rgb,history_rgb=rgb[:,:,192:640],history_times_s=[-.3,-.2,-.1,0.],
             history_speed_mps=np.zeros(4),poses_m=pose)
        mask=torch.zeros(8,256,448,dtype=torch.bool)
        mask[-1,64:90,50:110]=True
        raw=torch.ones(8,3,256,448)
        out,now,past,_=lookup(TestEncoder(),shot,wide,None,raw,mask)
        self.assertTrue(now.sum()>0 and not past.any() and not (now&~mask).any())
        self.assertTrue((out[0]==1).all() and out[-1].min()==0)
        shot.history_times_s=[-.3,-.2,-.1,-.1]
        with self.assertRaises(ValueError):observe(TestEncoder(),shot,wide)

if __name__=='__main__':unittest.main()
