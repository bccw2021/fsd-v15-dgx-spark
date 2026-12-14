"""Deterministic CPU checks for association, causal trajectory extrapolation and masking."""
import unittest
from types import SimpleNamespace
import json
import torch
import numpy as np
from .associate import path_for,WIDE,load
from .transport import kinematics,place,appearance


class Vehicles(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.k=np.array([[650.,0.,223.5],[0.,650.,127.5],[0.,0.,1.]])
        self.pose=np.tile(np.eye(4),(9,1,1))
        self.times=np.arange(4)*.1
        self.track=dict(anchor_x=464.,box=[430.,105.,490.,160.,.8],history=[
            dict(lag=1,time_s=.2,dx=8,dy=2),dict(lag=2,time_s=.1,dx=16,dy=4)])

    def test_mirror(self):
        path=kinematics(self.track,self.times,[0.,0.,0.],self.k,self.pose)
        mirror=dict(self.track,anchor_x=831-464.,box=[341.,105.,401.,160.,.8],
              history=[dict(h,dx=-h['dx']) for h in self.track['history']])
        other=kinematics(mirror,self.times,[0.,0.,0.],self.k,self.pose)
        np.testing.assert_allclose(np.array(other['centre_x'])+path['centre_x'],447.)
        self.assertAlmostEqual(other['deg_s'],-path['deg_s'])
        self.assertEqual(len(path['centre_x']),8)

    def test_reject_late_or_uncertain(self):
        self.track['history'][0]['time_s']=.4
        with self.assertRaises(AssertionError):
            kinematics(self.track,self.times,[0.,0.,0.],self.k,self.pose)
        self.track['history'][0].update(time_s=.2,dx=60)
        self.assertIsNone(kinematics(self.track,self.times,[0.,0.,0.],self.k,self.pose))

    def test_no_support_beyond_image(self):
        y,x=torch.meshgrid(torch.arange(256,dtype=torch.float32),torch.arange(448,dtype=torch.float32),indexing='ij')
        box=dict(self.track,box=[795.,100.,832.,150.,.95])
        uv,a=place(box,dict(centre_x=[220.]*8,scale=[1.]*8),self.k,x,y)
        self.assertTrue((a[(uv.abs()>1).any(-1)]==0).all())
        self.assertGreater(int(a.sum()),0)
        self.assertTrue((a>=0).all() and (a<=1).all())

    def test_matches_observations_only(self):
        used=0
        for path in sorted(path_for('curve-00').parent.glob('curve-*.json')):
            r=json.loads(path.read_text())
            with np.load(WIDE/(r['key']+'.npz')) as p:
                shot=SimpleNamespace(history_wide_rgb=p['rgb'],history_times_s=p['times'],
                    driver=dict(key=r['key'],history_ids=r['frame_ids'],cutoff_frame=r['frame_ids'][-1]))
            wide=torch.tensor(shot.history_wide_rgb).permute(0,3,1,2).float()/127.5-1
            for track in load(shot)['tracks']:
                if not track['trusted']:continue
                used+=1
                image,record=appearance(wide,track)
                self.assertTrue(torch.isfinite(image).all())
                self.assertTrue(all(h['frame']<r['frame_ids'][-1] for h in record['history']))
                self.assertEqual(len(record['history']),len(track['history']))
        self.assertGreater(used,0)


if __name__=='__main__':unittest.main()
