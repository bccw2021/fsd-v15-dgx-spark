"""Check the exact learned camera module on recorded inputs. Does not measure accuracy."""
import json
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from .ray_adapter import RUN, gate, CameraAdapter, adapt_camera
from .inputs import sha
from . import online
class TestAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=torch.load(RUN/'cache/dev-000.pt',map_location='cpu',weights_only=True)
        with np.load(RUN/'shots/dev-000.npz') as z:
            cls.poses=z['poses']
            cls.K=z['K']
        cls.x=cls.raw['condition']

    def test_identity_at_init(self):
        with torch.no_grad():
            after=CameraAdapter()(self.x,self.raw['yaw'],torch.tensor(self.K).float())
        self.assertTrue(torch.equal(self.x,after))
    def test_disabled(self):
        p=self.poses.copy()
        p[:,:3,:3]=np.eye(3)
        out,info=adapt_camera(self.x,p,self.K)
        self.assertTrue(torch.equal(self.x,out))
        self.assertEqual(info['gate'],[0,0,0])
        self.assertEqual(info['delta_rms'],0.)
        self.assertEqual(info['raw_ray_sha256'],info['adapted_ray_sha256'])
        y=torch.tensor([0.,-.50,.5,1.75,-3.,5.])
        self.assertEqual(gate(y).tolist(),[0,0,0,.5,1,1])
    def test_actual_checkpoint(self):
        before=self.x.clone()
        poses=self.poses.copy()
        after,record=adapt_camera(self.x,self.poses,self.K)
        self.assertEqual(record['checkpoint_sha256'],sha(RUN/'camera/best.pt'))
        self.assertTrue(torch.equal(after[:,:,720:],before[:,:,720:]))
        self.assertTrue(torch.equal(after[:,0],before[:,0]))
        self.assertTrue(torch.equal(before,self.x))
        self.assertTrue(np.array_equal(poses,self.poses))
        self.assertGreater(record['delta_rms'],0.)
        self.assertLessEqual(float((after-before).abs().max()),.80001)
        self.assertNotEqual(record['raw_ray_sha256'],record['adapted_ray_sha256'])
    def test_bad_pose(self):
        with self.assertRaises(ValueError):adapt_camera(self.x,self.poses[:8],self.K)
        p=self.poses.copy()
        p[1,0,2]=np.nan
        with self.assertRaises(ValueError):adapt_camera(self.x,p,self.K)
    def test_reject_unavailable_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);online.root_init(root)
            req=dict(trajectory='driver_joint',mode='fast',horizon='short',sources=['ds-curve-00'],seed=17)
            for bad in [dict(trajectory='driver_joint_base'),dict(mode='dense'),dict(horizon='long'),dict(sources=['nuscenes'])]:
                with self.assertRaises(ValueError):online.create_job(root,dict(req,**bad))
            online.create_job(root,req)
if __name__=='__main__':unittest.main()
