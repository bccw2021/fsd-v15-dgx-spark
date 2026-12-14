"""Regression tests for the frozen joint branch. No scoring labels are read."""
import copy
import unittest
import numpy as np
import torch

from .joint import JOINT_RUN, HEAD_RUN, KNOTS, _load, joint_prediction, read, mount_id, sha
from .inputs import observations


def case(key):
    data = read(HEAD_RUN/'cases'/key/'driver_head'/'driver.json')
    return data,observations('ds-'+key)


class JointTests(unittest.TestCase):
    def test_all_frozen_inputs_and_consistency(self):
        cases = read(HEAD_RUN/'gpu.json')
        self.assertEqual(len(cases),47)
        seen = set()
        stopped = 0
        for row in cases:
            original,obs = case(row['key'])
            before = copy.deepcopy(original)
            pred,poses = joint_prediction(original,obs)
            self.assertEqual(original,before)
            j,h,c = pred['joint'],pred['heading'],pred['camera']
            seen.add(j['mount_id'])
            self.assertEqual(h['input_sha256'],before['heading']['input_sha256'])
            for field in ('trajectories','scores','selected'):
                self.assertEqual(j['base_'+field],before[field])
            self.assertEqual(pred['selected'],int(np.argmax(pred['scores'])))
            self.assertEqual(h['checkpoint_sha256'],sha(JOINT_RUN/'best.pt'))
            self.assertEqual(c['xy_m'][5],pred['trajectories'][pred['selected']][0])
            self.assertEqual(h['yaw_right_deg'][4],h['trajectory_yaw_right_deg'][0])
            np.testing.assert_array_equal(poses[0],np.eye(4))
            np.testing.assert_allclose(poses[:,[2,0],3]*[100,-100],c['xy_m'],atol=1e-8,rtol=0)
            np.testing.assert_allclose(np.degrees(np.arctan2(poses[:,0,2],poses[:,2,2])),
                                       c['yaw_right_deg'],atol=1e-8,rtol=0)
            if pred['history_speed_mps'][-1]<=.1:
                self.assertTrue(c['stationary_hold'])
                stopped += 1
                np.testing.assert_array_equal(poses,np.tile(np.eye(4),(9,1,1)))
        self.assertEqual(stopped,8)
        self.assertEqual(seen,{0,1,2})

    def test_causal_inputs_and_rejection(self):
        pred,obs=case('tr2')
        with self.assertRaises(ValueError):
            joint_prediction(dict(pred,selected=(pred['selected']+1)%3),obs)
        with self.assertRaises(ValueError):
            joint_prediction(pred,dict(obs,times=obs['times']+.005))
        with self.assertRaises(ValueError):
            joint_prediction(dict(pred,key='missing'),obs)
        with self.assertRaises(ValueError):
            joint_prediction(dict(pred,joint={}),obs)
        with self.assertRaises(ValueError):
            mount_id('unrecognized','2018-06-01')

    def test_frozen_motion_input_active(self):
        pred,obs=case('tr2')
        base,_=joint_prediction(pred,obs)
        changed=copy.deepcopy(pred)
        changed['trajectories'][pred['selected']][-1][0]+=1.
        other,_=joint_prediction(changed,obs)
        self.assertEqual(base['heading'],other['heading'])
        self.assertNotEqual(base['trajectories'],other['trajectories'])
        self.assertEqual(base['camera'],{**other['camera'],'raw_selected_xy_m':base['camera']['raw_selected_xy_m']})

    def test_model_integration_and_gradients(self):
        from .joint import JointHead
        model=JointHead()
        xy,yaw,_=model(torch.full((1,16),6.),torch.full((1,16),-40.),torch.zeros(1),torch.zeros(1))
        self.assertGreater(yaw[0,7],0.)
        self.assertLess(xy[0,7,1],0.)
        xy.sum().backward()
        self.assertGreater(model.heading.net[-1].weight.grad.norm(),0.)
        self.assertGreater(model.speed_net[-1].weight.grad.norm(),0.)

    def test_checkpoint_selection(self):
        rows=read(JOINT_RUN/'epochs.json')
        best=read(JOINT_RUN/'selection.json')
        self.assertEqual(len(rows),24)
        self.assertEqual(best['epoch'],min(rows,key=lambda r:r['selection'])['epoch'])
        self.assertEqual(_load()[1],best['checkpoint_sha256'])
        self.assertEqual(sha(JOINT_RUN/'last.pt'),best['last_sha256'])
        self.assertEqual(_load()[0].heading.seconds[list(KNOTS)].tolist(),[i*.5 for i in range(1,9)])


if __name__=='__main__':
    unittest.main()
