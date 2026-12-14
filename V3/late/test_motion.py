"""Mechanics tests only. Never include synthetic inputs in accuracy reports."""
import unittest
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import torch
from .reliable import motion
from .smooth import uniform
from .support import taper,coherent
from .uncover import historical_mask,fill_background
from .movement import build,transport

class Motion(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.K=np.asarray([[650.,0.,223.5],[0.,650.,127.5],[0.,0.,1.]])
        self.ts=np.arange(4)*.1
        self.pose=np.tile(np.eye(4),(9,1,1))
        self.tr=dict(box=[660.,100.,720.,132.,.89],history=[
            dict(source='detector',time_s=self.ts[3-i],lag=i,dy=-i,dx=45*i,
                 box=[660+45*i,100.,720+45*i,132.-i,.91]) for i in (1,2)])
        self.p=dict(centre_x=np.linspace(460,180,8).tolist(),scale=[1.]*8,deg_s=-8.)

    def apply(self,fn=uniform):
        return fn(self.tr,self.ts,self.K,self.pose,deepcopy(self.p))

    def test_velocity_no_switch(self):
        p=self.apply()
        self.assertIn('range_gain',p)
        self.assertGreater(p['scale'][-1],1.)
        self.assertLessEqual(max(p['range_gain']),1.8)
        np.testing.assert_allclose(np.diff(p['centre_x']),-45)
        d=np.array(p['vertical_px'])+(116.-127.5)*(np.array(p['scale'])-np.asarray(self.apply(motion)['scale']))
        np.testing.assert_allclose(d,self.apply(motion)['vertical_px'])

    def test_reverse_or_missing_vertical(self):
        self.tr['history'][1]['dy']=1
        self.assertEqual(self.apply(motion),self.p)
        self.tr['history'].pop(0)
        self.assertEqual(self.apply(motion),self.p)

    def test_no_extrapolation_on_clipped_box(self):
        self.tr['box'][2]=832.
        self.assertEqual(self.apply(),self.p)

    def test_reject_ambiguous_crossing(self):
        self.tr['history'][1]['dx']=50.
        self.assertNotIn('transverse_px',self.apply())
        self.tr['history'][1]['source']='patch'
        self.assertNotIn('range_gain',self.apply())

    def test_symmetric_image_motion(self):
        p=self.apply()
        def flip(box):
            l,t,r,b,s=box
            return [831-r,t,831-l,b,s]
        self.tr['box']=flip(self.tr['box'])
        for h in self.tr['history']:
            h['dx']=-h['dx']
            h['box']=flip(h['box'])
        self.p['centre_x']=(447-np.array(self.p['centre_x'])).tolist()
        self.p['deg_s']*=-1
        q=self.apply()
        np.testing.assert_allclose(np.array(p['centre_x'])+q['centre_x'],447.)
        np.testing.assert_allclose(p['scale'],q['scale'])

    def test_scoped_reset(self):
        from unittest.mock import patch
        from .movement import source
        self.pose[-1,0,2]=.5
        shot=SimpleNamespace(poses_m=self.pose,depth_m=torch.ones(1))
        initial=transport.project,transport.place,transport.kinematics
        with patch.object(source,'build',side_effect=RuntimeError('check')):
            with self.assertRaises(RuntimeError):build(None,None,shot,None,motion)
        self.assertEqual(initial,(transport.project,transport.place,transport.kinematics))

class Recovery(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.raw=torch.zeros(8,3,256,448)
        self.wide=torch.full((4,3,256,832),.4)
        self.mask=torch.zeros(8,256,448,dtype=torch.bool)
        self.mask[:,90:102,150:161]=True
        self.meta=dict(history_yaw_deg=[0.,0.,0.])
        self.rec=dict(detections=[[],[],[]],tracks=[])
        self.shot=SimpleNamespace(K=np.asarray([[650.,0.,223.5],[0.,650.,127.5],[0.,0.,1.]]),
                                  poses_m=np.tile(np.eye(4),(9,1,1)))

    def restore(self):
        return fill_background(self.raw,self.mask,self.wide,self.shot,self.meta,self.rec)

    def test_agreement_no_early_edits(self):
        out,used=self.restore()
        self.assertFalse(used[:4].any())
        self.assertTrue(torch.equal(used[4:],self.mask[4:]))
        self.assertTrue((out[:4]==0).all())
        self.assertTrue((out[4:,0][self.mask[4:]]>0).all())
        self.assertFalse(out[:,0][~self.mask].any())

    def test_hidden_or_disagree(self):
        self.rec['detections']=[[dict(box=[340,88,356,108,.8])]]*2+[[]]
        self.assertFalse(self.restore()[1].any())
        self.rec['detections']=[[],[],[]]
        self.wide[0]=-1
        self.wide[1]=1
        self.assertFalse(self.restore()[1].any())

    def test_only_missing_rays(self):
        grids=torch.zeros(8,256,448,2)
        grids[...,0]=2.5
        out,log=taper(self.wide,self.raw,grids,self.mask,.7)
        self.assertFalse(out[:4].any())
        self.assertFalse(out[:,0][~self.mask].any())
        self.assertTrue(out[4:].any())
        self.assertEqual(sum(log['affected']),int(self.mask[4:].sum()))
        grids[...,0]=1.
        self.assertTrue(torch.equal(taper(self.wide,self.raw,grids,self.mask,.7)[0],self.raw))

if __name__=='__main__':unittest.main()
