"""CPU tests for camera geometry, temporal packing, and supervision boundaries."""
import unittest
from math import cos, sin

import numpy as np
import torch

from .bridge import poses, observation_grid, design, refine
from .build_kernel import build
from .can import last
from .common import V, check_vendor
from .flash import camera_inputs, scheduler, prompt_tokens
from .train import fixed_heading_labels


def sequence():
    k = np.array([[620.,0,223.5],[0,610.,127.5],[0,0,1.]])
    p = np.repeat(np.eye(4)[None],9,axis=0)
    p[:,2,3]=np.arange(9)*.3
    q = p.copy()
    for turn, pose in zip(np.arange(9)*.05, q):
        pose[:3,:3] = [[cos(turn),0,sin(turn)],[0,1,0],[-sin(turn),0,cos(turn)]]
    return k,p,q


class TestFlash(unittest.TestCase):
    def test_pinned(self):
        self.assertEqual(len(check_vendor()),40)
        self.assertEqual((V/'kernel.py').read_text(),build())
        np.testing.assert_allclose(scheduler().sigmas,[1,15/16,5/6,5/8])
        ids, mask, n = prompt_tokens()
        self.assertEqual(ids[0,n-1],1)
        self.assertEqual(mask.sum(),n)
        self.assertEqual(ids.shape,(1,512))

    def test_camera_matches_independent_rays(self):
        k,p,q = sequence()
        fields = camera_inputs(k,p,q,'cpu')
        rel = fields['rel_pose_embedding'][0].float().reshape(3,12,4).permute(0,2,1).reshape(12,3,4)
        for j,i in enumerate([0,0,0,0,*range(1,9)]):
            np.testing.assert_allclose(rel[j],(np.linalg.inv(p[i])@q[i])[:3],atol=.002)
            for key,a in [('cond_plucker_embedding',p),('control_camera_latents_input',q)]:
                vec = fields[key][0,:,j//4,88,340].float().reshape(6,4)[:,j%4]
                d = a[i,:3,:3]@np.linalg.solve(k,[340.,88.,1.])
                d /= np.linalg.norm(d)
                np.testing.assert_allclose(vec,np.r_[np.cross(a[i,:3,3],d),d],atol=.004)
        self.assertGreater(float(rel[-1,0,2]),0)

    def test_invalid_pose(self):
        _,p,q=sequence()
        p[1,1,1]=-1.
        q[0,0,3]=1.
        for bad in (p,q):
            with self.assertRaises(ValueError):
                poses(bad)

    def test_cutoff(self):
        t=np.array([.7,.91,1.001])
        v=np.array([5,7,18])
        self.assertEqual(last(t,v,1.)['speed_mps'],7)
        self.assertEqual(last(t,v,.91)['speed_mps'],7)
        for cutoff in [.6,.89,2.]:
            with self.assertRaises(ValueError):
                last(t,v,cutoff)

    def test_static_and_missing(self):
        k,p,_=sequence()
        p[:,2,3]=0
        g,c,v=observation_grid(torch.full((256,448),float('nan')),k,p)
        self.assertEqual(float(c.max()),0.)
        self.assertTrue(v.all())
        feature=torch.randn(1,384,16,28)
        z=torch.randn(1,16,3,32,56)
        x=design(feature,z,g,c,v)
        self.assertEqual(x.shape,(2,32,56,417))
        self.assertTrue(torch.isfinite(x).all())
        w=torch.randn(417,16)
        projected=refine(z,x,w)
        self.assertTrue(torch.equal(projected[:,:,:1],z[:,:,:1]))
        self.assertLess(float((projected-z).abs().max()),.451)
        target=torch.rand(9,3,256,448)
        aligned,mask,keep=fixed_heading_labels(target,p[:,:3,:3],k)
        self.assertTrue(torch.equal(target[0],aligned[0]))
        self.assertGreater(float(keep.float().mean()),.90)
        self.assertLess(float((target[1:]-aligned[1:]).abs().mean()),.001)


if __name__=='__main__':
    unittest.main()
