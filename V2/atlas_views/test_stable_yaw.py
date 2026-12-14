"""Synthetic rotations check conventions and sensitivity, never model quality."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from . import online
from .driver_camera import driver_poses
from .inputs import default_K
from .stable_yaw import cv2, orient
from .test_driver_camera import prediction


def example(curvature, *, texture=True, speed=1.):
    d = prediction(speed=speed)
    s = np.arange(1, 9)*.5*speed
    x = np.sin(curvature*s)/curvature if curvature else s
    y = (np.cos(curvature*s)-1)/curvature if curvature else np.zeros_like(s)
    d['trajectories'] = [np.column_stack((x,y)).tolist() for _ in range(3)]
    ids = np.array([i+j for i in (10,20,30,40) for j in (-6,-4,-2,0)])
    times = (ids-40)*.05
    d.update(history_ids=ids.tolist(), cutoff_frame=40, history_timestamp_s=times[3::4].tolist())
    K = default_K()
    raw = np.zeros((256,448,3),dtype='uint8')
    if texture:
        rng = np.random.default_rng(17)
        for u,v in rng.integers([0,0],[448,256],size=(800,2)):
            cv2.circle(raw,(u,v),2,(192,230,144),-1)
    rgb = []
    for angle in curvature*speed*times:
        c, sn = np.cos(angle), np.sin(angle)
        # Reproject a static, distant scene into each historical camera.
        H = K @ [[c,0,-sn],[0,1,0],[sn,0,c]] @ np.linalg.inv(K)
        rgb.append(cv2.warpPerspective(raw,H,(448,256)))
    return d,dict(rgb=np.stack(rgb), times=times, ids=ids, K=K)


def stable(d, obs):
    original, camera = driver_poses(d)
    before = original.copy()
    new, meta = orient(original,camera,d,obs,'driver_stable')
    json.dumps(meta,allow_nan=False)
    np.testing.assert_array_equal(before,original)
    assert original[:, :, 3].tobytes() == new[:, :, 3].tobytes()
    np.testing.assert_allclose(np.linalg.det(new[:, :3, :3]),1.,atol=1e-12)
    np.testing.assert_array_equal(new[0],np.eye(4))
    return new, meta


class StableHeading(unittest.TestCase):
    def test_signed_low_speed_bends(self):
        results = []
        for k in (.2,-.2):
            d,obs = example(k)
            poses,meta = stable(d,obs)
            self.assertGreaterEqual(meta['visual']['used'],4)
            self.assertAlmostEqual(meta['visual']['rate_dps'],np.degrees(k),delta=.3)
            self.assertAlmostEqual(meta['curve']['curvature_right_per_m'],k)
            yaw = np.degrees(np.arctan2(poses[:,0,2],poses[:,2,2]))
            np.testing.assert_allclose(yaw,np.degrees(k*np.arange(9)/10),atol=.25)
            results.append(yaw)
        np.testing.assert_allclose(results[0],-results[1],atol=.25)

    def test_textureless_fallback(self):
        d,obs = example(-.2,texture=False)
        _,meta = stable(d,obs)
        self.assertIsNone(meta['visual']['rate_dps'])
        self.assertAlmostEqual(meta['yaw_right_deg'][-1],np.degrees(-.16),delta=.25)
        d['trajectories'][0] = [[x,-y] for x,y in d['trajectories'][0]]
        _,uncertain = stable(d,obs)
        self.assertLess(abs(uncertain['yaw_right_deg'][-1]),2.)

    def test_stationary_moving_objects_and_ambiguous_low_speed(self):
        d,obs = example(0., speed=0.)
        d['trajectories'][1][:2] = [[0.,.2],[.01,-.2]]
        poses,meta = stable(d,obs)
        self.assertTrue(meta['stationary_hold'])
        self.assertEqual(poses.tobytes(),np.tile(np.eye(4),(9,1,1)).tobytes())
        d,obs = example(0.,speed=.4)
        d['trajectories'][1][:2] = [[.09,-.05],[.285,-.226]]
        _,meta = stable(d,obs)
        self.assertGreater(meta['original_yaw_right_deg'][-1],40)
        self.assertLess(abs(meta['yaw_right_deg'][-1]),.1)

    def test_causal_boundary_and_gap(self):
        d,obs = example(.1)
        a,_ = stable(d,obs)
        b,_ = stable({**d,'reference':{'future_yaw_deg':-50}},{**obs,'future':None})
        np.testing.assert_array_equal(a,b)
        with self.assertRaises(ValueError):
            stable({**d,'cutoff_frame':38},obs)
        obs['times'][-2] -= .09
        with self.assertRaises(ValueError):
            stable(d,obs)

    def test_request_scope(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)/'live'
            online.root_init(root)
            args = dict(sources=['day','night'],mode='fast',trajectory='driver_stable',
                        seed=17,horizon='short')
            for extra in (dict(horizon='long'),dict(mode='dense'),dict(sources=['nuscenes']),
                          dict(trajectory='driver_fixed'),dict(forwards=1)):
                with self.assertRaises(ValueError):
                    online.create_job(root,{**args,**extra})
            self.assertEqual(online.create_job(root,args)['trajectory'],'driver_stable')
