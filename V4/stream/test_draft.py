"""CPU-only contract checks. Numerical test tensors do not measure road quality."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from . import draft
from V3.turn import retrieve


class DraftTest(unittest.TestCase):
    def test_bilinear_and_voting_support(self):
        # Four subpixel phases, borders and isolated gaps in nonadjacent frames.
        m = torch.zeros((3, 256, 448), dtype=torch.bool)
        m[0, :4, :4] = True
        m[0, -1, -1] = True
        m[2, 67, 103] = True
        m[2, 98, 360] = True
        a,b = draft._support(m)
        self.assertFalse(a[1].any())
        self.assertFalse(b[1].any())
        self.assertTrue(a[2,66,104])
        self.assertFalse(a[2,65,104])
        x = torch.arange(b.numel(), dtype=torch.float32).view(b.shape)
        def up(q):
            return F.interpolate(q[:,None], scale_factor=4, mode='bilinear',align_corners=False)[:,0]
        self.assertTrue(torch.equal(up(x)[a], up(x*b)[a]))

    def test_rays_and_votes(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.set_num_threads(2)
        torch.random.default_generator.manual_seed(17)
        k = torch.tensor([[650.,0.,415.5],[0.,650.,127.5],[0.,0.,1.]])
        p = torch.eye(4).repeat(4,1,1)
        p[:3,0,3] = torch.tensor([.21,.14,.07])
        shot = SimpleNamespace(poses_m=torch.eye(4).repeat(9,1,1).numpy())
        shot.poses_m[1:,2,3] = np.arange(1,9)*.35
        inv = torch.rand(4,256,832)*.006+.02
        features = torch.randn(1,384,16,52)+.05*torch.randn(4,384,16,52)
        wide = torch.rand(1,3,256,832)+.15*torch.rand(4,3,256,832)
        rgb = torch.rand(8,256,448,3).permute(0,3,1,2)
        def observe(*args):
            return k,p,inv,features,{}
        def compare(outside):
            vr = retrieve.lookup(None,shot,wide,None,rgb.clone(),outside)
            info = {}
            got = draft._sparse_lookup(None,shot,wide,None,rgb.clone(),outside,info)
            for a,b in zip(vr[:3],got[:3],strict=True):
                self.assertTrue(torch.equal(a,b))
            self.assertEqual(vr[3],got[3])
            if outside.any():
                self.assertLess(info['vote_sites'],info['vote_dense'])
                self.assertLess(info['coarse_sites'],info['coarse_dense'])
        with patch.object(retrieve,'observe',observe):
            m = torch.zeros((8,256,448),dtype=torch.bool)
            compare(m)
            m[-1,0,0] = True
            compare(m)
            m[1,-10:,:] = True
            m[4,43:145,364:] = True
            m[7,66:115,0:29] = True
            compare(m)
            original = retrieve.lookup(None,shot,wide,None,rgb.clone(),m)
            self.assertTrue(original[1].any())
            self.assertTrue(original[2].any())

    def test_geometry_expires_on_change(self):
        counter = dict(reused_grids=0)
        count = []
        def compute(depth,k,p):
            count.append(True)
            return depth.clone(),depth.clone(),depth.clone()
        get = draft._cached_grid(compute,counter)
        depth = torch.ones(2,3,4)
        k = np.eye(3)
        p = np.eye(4)
        g = get(depth[-1],k,p)
        self.assertIs(get(depth[-1],k,p),g)
        self.assertEqual(len(count),1)
        g = get(depth[-1],k,p)
        g[0][0,0] = 2.
        self.assertIsNot(get(depth[-1],k,p),g)
        p[1,3] += 1.
        get(depth[-1],k,p)
        k[0,2] += 1.
        get(depth[-1],k,p)
        depth[-1,0,0] += 1.
        get(depth[-1],k,p)
        self.assertEqual(len(count),6)
        self.assertEqual(counter['reused_grids'],1)


if __name__=='__main__':
    unittest.main()
