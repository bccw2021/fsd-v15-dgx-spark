"""Contract checks on actual V2 observations; no GPU inference required."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from . import online
from .driver_camera import driver_poses
from .heading import _load, camera_with_heading, inputs_for, predict_heading
from .inputs import HEAD_RUN, observations


class LearnedHeading(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pred=json.loads((HEAD_RUN.parent/'v2-yaw-20261213/cases/tr2/driver_stable/driver.json').read_text())
        cls.obs=observations('day')
        cls.model,cls.digest,recs=_load()
        cls.record=recs['tr2']

    def test_contract(self):
        d=self.pred
        p=predict_heading(d,self.obs)
        self.assertEqual(p['checkpoint_sha256'],self.digest)
        self.assertEqual(p['times_s'],[i/10 for i in range(1,9)])
        self.assertEqual(p['trajectory_times_s'],[i/2 for i in range(1,9)])
        self.assertEqual(p['yaw_right_deg'][4],p['trajectory_yaw_right_deg'][0])
        poses,cam=driver_poses(d)
        before=poses.copy()
        new,meta=camera_with_heading(poses,cam,p)
        np.testing.assert_array_equal(poses,before)
        np.testing.assert_array_equal(new[:,:,3],before[:,:,3])
        np.testing.assert_allclose(np.linalg.det(new[:,:3,:3]),1,atol=1e-12)
        np.testing.assert_allclose(np.degrees(np.arctan2(new[:,0,2],new[:,2,2])),meta['yaw_right_deg'])
        self.assertEqual(cam['xy_m'],meta['xy_m'])
        self.assertEqual(meta['yaw_right_deg'],[0.]+p['yaw_right_deg'])
        with self.assertRaises(ValueError):
            camera_with_heading(poses,cam,dict(p,times_s=p['times_s'][1:]))

    def test_no_missing_stale_future_or_mismatched_wheel(self):
        def check(r):
            with self.assertRaises(ValueError):inputs_for(self.pred,self.obs,r)
        check(None)
        check(dict(self.record,key='curve-00'))
        check(dict(self.record,clip_sha256='bad'))
        for k,val in [('steer_deg',np.nan),('steer_deg',999),
                      ('steer_time',self.record['t'][-1]+.001),
                      ('steer_time',self.record['t'][-1]-.101),
                      ('speed_mps',-1)]:
            r=copy.deepcopy(self.record)
            r[k][-1]=val
            check(r)

    def test_odd_symmetry_and_park(self):
        v,s,device=inputs_for(self.pred,self.obs,self.record)
        f=self.model
        self.assertEqual(sum(x.numel() for x in f.parameters()),4463)
        torch.testing.assert_close(f(v,s,device),-f(v,-s,device),rtol=0,atol=0)
        v[0,-1]=0
        self.assertEqual(f(v,s,device)[0,:8].count_nonzero().item(),0)

    def test_online(self):
        args=dict(trajectory='driver_head',sources=['ds-curve-00'],seed=17,mode='fast',horizon='short')
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            online.root_init(root)
            clips=online.catalog(root)
            curve_names=[v[1] for k,v in clips.items() if k.startswith('ds-curve-')]
            self.assertEqual(len(set(curve_names)),24)
            for bad in [dict(horizon='long'),dict(sources=['nuscenes']),dict(mode='dense')]:
                with self.assertRaises(ValueError):
                    online.create_job(root,{**args,**bad})
            online.create_job(root,args)

if __name__=='__main__':unittest.main()
