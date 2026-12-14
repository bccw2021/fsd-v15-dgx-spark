"""CPU checks on actual training tensors and learned checkpoint."""
import unittest
import numpy as np
import torch
from .paths import RUN
from .gate import apply,restore,read,ROOT,objective,training_data

class Verification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module=restore('cpu')
        with np.load(RUN/'fit/latents/right-00.npz') as f:
            cls.src=torch.from_numpy(f['source']).bfloat16()
            cls.pred=torch.from_numpy(f['prediction']).bfloat16()
            cls.missing=torch.from_numpy(f['missing'])
            cls.pose=f['poses']
    def test_no_unrequested_change(self):
        out,m=apply(self.module,self.src,self.pred,self.missing,np.tile(np.eye(4),(9,1,1)))
        self.assertIsNone(m)
        self.assertIs(self.pred,out)
    def test_convex_and_causal_boundary(self):
        out,a=apply(self.module,self.src,self.pred,self.missing,self.pose)
        self.assertTrue((a>=0).all() and (a<=.97).all())
        self.assertTrue(torch.equal(out[:,:,0],self.pred[:,:,0]))
        self.assertFalse(torch.equal(out[:,:,1:],self.pred[:,:,1:]))
        self.assertTrue((out>=torch.minimum(self.src,self.pred)).all())
        self.assertTrue((out<=torch.maximum(self.src,self.pred)).all())
    def test_training_only(self):
        data,files=training_data()
        report=read(ROOT/'summary.json')
        self.assertEqual(files,report['config']['source_files'])
        s,p,target,x,w=data
        self.assertEqual(x.size(0),100)
        v=objective(torch.lerp(p,s,self.module(x)),target,w)
        self.assertAlmostEqual(float(v),report['objective']['gate'],places=6)
        self.assertTrue(all(not p.requires_grad for p in self.module.parameters()))
