"""CPU math tests inside the frozen prediction environment."""
import unittest
from unittest.mock import patch
import numpy as np
import torch
from .ranging import project
from .bounded import bounded
from .tangent import conservative
from .layers import order_mix,depth_stats
from .texture import Fill,blend
from .canopy import illuminate

class TestGeometry(unittest.TestCase):
    def setUp(self):
        self.pose=np.tile(np.eye(4),(9,1,1))
        self.k=np.array([[650.,0,223.5],[0,650.,127.5],[0,0,1.]])
        self.t={'box':[655.,101.,687.,117.,.75],'history':[{'lag':1,'box':[696.,101.,728.,117.,.86]}]}
        self.path={'centre_x':[240.]*8,'scale':[1.]*8,'deg_s':-3.5,'observed_axial_m':[[0,40.,.1]]}
        self.meta=dict(observed_times=[0.,.1,.2,.3],forward_arc_m=[.9,.6,.3],vertical_shift_px=[0.,0.,0.])
    def test_projection(self):
        th=.32
        self.pose[1:,2,3]=.4*np.arange(1,9)
        x,s,v=project(self.k,self.pose,0.,40.,0.,4.,4.)
        np.testing.assert_allclose(x,223.5)
        np.testing.assert_allclose(s,40/(40-.4*np.arange(1,9)))
        np.testing.assert_allclose(v,[0,0])
        r=self.pose
        r[1:]=np.eye(4)
        r[1:,0,0]=r[1:,2,2]=np.cos(th)
        r[1:,0,2]=np.sin(th)
        r[1:,2,0]=-np.sin(th)
        x,s,_=project(self.k,r,th,40.,0.,0.,0.)
        np.testing.assert_allclose(x,223.5)
        np.testing.assert_allclose(s,np.cos(th))
    def test_order_changes(self):
        # Two opaque silhouettes swap foreground order in frame 5.
        raw=torch.zeros((8,3,256,448))
        a=torch.ones_like(raw[:,0])
        z=np.array([1,1,1,1,3,3,3,3])
        out,area,ids=order_mix(raw,[(raw+1,a,.9,z),(raw-1,a,.7,4-z)])
        self.assertTrue((out[:4]==1).all() and (out[4:]==-1).all())
        self.assertEqual(ids,[[1,0]]*4+[[0,1]]*4)
        np.testing.assert_allclose(area[:,0,0,0],[.9,.7],atol=1e-6)
    def test_missing_and_mixed(self):
        d=np.full((4,256,832),np.nan)
        self.assertEqual(depth_stats(self.t,d),[])
        d[:]=30.
        self.assertEqual(depth_stats(self.t,d),[[0,30.,0.],[1,30.,0.]])
        d[:,:,::2]=100
        self.assertEqual(depth_stats(self.t,d),[])
    def test_gating(self):
        p,d=conservative(self.t,self.path.copy(),np.ones(8)*40,self.meta,self.k,self.pose)
        self.assertTrue('motion_3d' in p and np.isfinite(d).all())
        self.assertTrue(np.all(np.array(p['scale'])<=1.45))
        for override in [dict(deg_s=3.5),dict(observed_axial_m=[]),dict(observed_axial_m=[[0,40.,30.]])]:
            alt=self.path|override
            p,d=conservative(self.t,alt.copy(),np.ones(8)*40,self.meta,self.k,self.pose)
            self.assertEqual(alt,p)
    def test_clipped(self):
        self.t['box'][2]=832.
        p,d=conservative(self.t,self.path.copy(),None,self.meta,self.k,self.pose)
        self.assertEqual(self.path,p)
    def test_temporal_guard(self):
        self.meta['vertical_shift_px']=[6.,4.,2.]
        self.path['deg_s']=.6
        p,_=conservative(self.t,self.path.copy(),None,self.meta,self.k,self.pose)
        self.assertTrue(max(map(abs,p['vertical_px']))<=.45*16)
        self.meta['vertical_shift_px'][-1]=-1.
        q,_=conservative(self.t,self.path.copy(),None,self.meta,self.k,self.pose)
        self.assertEqual(self.path,q)
    def test_no_future_in_adapter(self):
        z=torch.randn(1,16,3,32,56)
        adapter=Fill()
        adapter.net[-1].bias.data.fill_(1.)
        mask=torch.ones(8,256,448,dtype=torch.bool)
        mask[:,:,:224]=False
        with patch('V3.occlusion.layers.readout',return_value=(z,torch.zeros(2,1,32,56))):
            out,_=blend(None,z,z,dict(void=mask),None,None,{},adapter,1.)
        self.assertTrue(torch.equal(z[:,:,:2],out[:,:,:2]))
        self.assertTrue(torch.equal(z[:,:,:,:,0:28],out[:,:,:,:,0:28]))
        self.assertFalse(torch.equal(z,out))
    def test_support(self):
        full=torch.ones(3,608,832)
        full[:,:,680:756]=.2
        raw=torch.zeros((8,3,256,448))
        grid=torch.ones(8,256,448,2)*3
        m=torch.ones_like(grid[...,0],dtype=torch.bool);m[:,:,:224]=False
        z,_=illuminate(full,full[:,176:432][None].expand(4,-1,-1,-1),raw,grid,m,.7,.8,96)
        self.assertTrue(torch.equal(raw[:4],z[:4]))
        self.assertTrue(torch.equal(raw[:,:,:,:224],z[:,:,:,:224]))
        self.assertTrue((z[4:,:,:,224:]!=0).any())

if __name__=='__main__':unittest.main()
