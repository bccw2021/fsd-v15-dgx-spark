import unittest
import numpy as np
from .entry import sliver,peak
from .strata import low
from .daylight import supported
from .crossroad import approaching
import torch
from unittest.mock import patch

class EntryTest(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(17)
        self.frames=rng.uniform(20,200,(2,256,832)).astype(np.float32)
        self.frames[0,98:120,824:830]=self.frames[1,96:118,776:782]
        self.t=dict(box=[776.,96.,806.,118.,.84],trusted=False,history=[])

    def test_both_sides(self):
        f=self.frames
        obs=sliver(f,self.t)
        self.assertEqual((obs['dx'],obs['dy'],obs['fb']),(48,2,[0,0]))
        obs=sliver(f[:,:,::-1],self.t|dict(box=[26.,96.,56.,118.,.84]))
        self.assertEqual((obs['dx'],obs['dy'],obs['fb']),(-48,2,[0,0]))

    def test_reject_missing_untrusted_or_already_tracked(self):
        self.assertIsNone(sliver(np.zeros_like(self.frames),self.t))
        self.assertIsNone(sliver(self.frames,self.t|dict(trusted=True)))
        self.assertIsNone(sliver(self.frames,self.t|dict(history=[1])))
        self.assertIsNone(sliver(self.frames,self.t|dict(box=[776,96,832,118,.8])))
        self.assertIsNone(sliver(self.frames,self.t|dict(box=[776,96,806,118,.4])))
        self.frames[1,96:118,735:741]=self.frames[1,96:118,776:782]
        self.assertIsNone(sliver(self.frames,self.t))

    def test_contrast_gate(self):
        grid=torch.ones((8,256,448,2))*2.5
        full=torch.zeros((3,608,832))
        raw=torch.zeros((8,3,256,448))
        void=grid[...,0]>0
        wide=full[:,176:432][None].expand(4,-1,-1,-1)
        a,_=supported(full,wide,raw,grid,void,.7,.65,94)
        self.assertTrue(torch.equal(a,raw))
        full[:,176:240,-32:]=.5
        void[:,:,:384]=False
        b,info=supported(full,wide,raw,grid,void,.7,.65,94)
        self.assertGreater(info['contrast'],0)
        self.assertTrue(torch.equal(b[:4],raw[:4]) and torch.equal(b[:,:,:,:384],raw[:,:,:,:384]))
        self.assertGreater(b[7,0,10,-1].item(),0.)
        # A trusted near ray is unchanged when the rest of the mask changes.
        self.assertTrue(torch.isfinite(b).all())

if __name__=='__main__':unittest.main()
