"""Small geometry / isolation / gradient checks; no synthetic accuracy claims."""
from pathlib import Path
import sys
import unittest
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.reality_geometry import intrinsics,project,reproject
from scripts.reality_model import VisualGenerator


class GeometryTests(unittest.TestCase):
    def test_depth_collision_keeps_nearest_surface(self):
        image=np.zeros((3,5,3),np.float32);image[1,1]=[1,0,0];image[1,2]=[0,1,0]
        depth=np.zeros((3,5));depth[1,1]=1;depth[1,2]=2
        k=np.array([[2.,0,2],[0,2.,1],[0,0,1.]])
        move=np.eye(4);move[0,3]=1
        rendered,z,mask=reproject(image,depth,k,move)
        np.testing.assert_array_equal(rendered[1,3],[1,0,0]);self.assertEqual(z[1,3],1);self.assertEqual(mask.sum(),1)

    def test_history_stream_and_missing_observations(self):
        from scripts.reality_history import GeneratedHistory
        h=GeneratedHistory();key=('scene',0,0,1);value=object()
        for next_key,frame,timestamp,valid in [(key,2,2/30,True),(('other',0,0,1),2,2/30,True),
            (('scene',0,1,2),2,2/30,True),(key,3,3/30,True),(key,2,1.,True),(key,2,2/30,False)]:
            h.put(key,1,1/30,value)
            got=h.get(next_key,frame,timestamp,valid)
            self.assertEqual(got is value,next_key==key and frame==2 and timestamp==2/30 and valid)

    def test_known_projection(self):
        k=np.array([[10.,0,4],[0,10.,3],[0,0,1.]])
        xy,valid=project(np.array([[2.,1.,5.],[0.,0.,-1.]]),k)
        np.testing.assert_allclose(xy[0],[8.,5.]);self.assertFalse(valid[1])

    def test_identity_and_unknown(self):
        image=np.arange(8*12*3,dtype=np.float32).reshape(8,12,3)
        depth=np.full((8,12),2.);depth[0,0]=0
        rendered,z,mask=reproject(image,depth,intrinsics(8,12),np.eye(4))
        np.testing.assert_array_equal(rendered[mask],image[mask]);self.assertFalse(mask[0,0])
        np.testing.assert_allclose(z[mask],2)

    def test_translation_and_zbuffer(self):
        image=np.zeros((3,5,3),np.float32);image[1,2]=[1,0,0]
        depth=np.zeros((3,5));depth[1,2]=2
        k=np.array([[2.,0,2],[0,2.,1],[0,0,1.]])
        move=np.eye(4);move[0,3]=1
        rendered,_,mask=reproject(image,depth,k,move)
        np.testing.assert_array_equal(rendered[1,3],[1,0,0]);self.assertEqual(mask.sum(),1)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2);torch.manual_seed(17)
        cls.model=VisualGenerator(width=8)
        cls.features=torch.randn(2,64,384)
        cls.geometry=torch.zeros(2,2,16,24)
        cls.view=torch.zeros(2,16)

    def test_gradient_and_rng_isolation(self):
        batch={'features':self.features,'geometry':self.geometry,'view':self.view,'target':torch.rand(2,3,16,24)*2-1}
        self.model.zero_grad()
        loss=self.model.loss(batch,torch.Generator().manual_seed(5));loss.backward()
        self.assertGreater(float(self.model.uv_adapter[1].weight.grad.abs().sum()),0)
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in self.model.parameters()))
        before=torch.get_rng_state().clone()
        first=self.model.sample(self.features,self.geometry,self.view,torch.Generator().manual_seed(7),steps=2)
        torch.testing.assert_close(before,torch.get_rng_state(),rtol=0,atol=0)
        second=self.model.sample(self.features,self.geometry,self.view,torch.Generator().manual_seed(7),steps=2)
        torch.testing.assert_close(first,second,rtol=0,atol=0)

    def test_invalid_history_is_masked(self):
        noisy=torch.randn(2,3,16,24);t=torch.ones(2)
        expected=self.model(noisy,t,self.features,self.geometry,self.view)
        actual=self.model(noisy,t,self.features,self.geometry,self.view,torch.full_like(noisy,float('nan')),torch.zeros(2,1,16,24))
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)

    def test_real_pair_contract(self):
        from scripts.reality_data import RealityPairs
        from torch.utils.data import DataLoader
        root=Path('runs/reality-view-20261203/smoke-data')
        if not (root/'manifest.json').exists():self.skipTest('Real paired fixture is unavailable')
        data=RealityPairs(root,'train');batch=next(iter(DataLoader(data,batch_size=2)))
        self.assertEqual(batch['geometry'].dtype,torch.float32)
        loss=self.model.loss(batch,torch.Generator().manual_seed(11))
        self.assertTrue(torch.isfinite(loss))
        # The condition construction cannot open the target RGB or target depth.
        original=data.load;opened=[]
        def traced(path):
            opened.append(str(path));return original(path)
        data.load=traced;data.condition(*data.items[0])
        self.assertFalse(any('125cm_30deg-rgb' in p or '125cm_30deg-depth' in p for p in opened))


if __name__=='__main__':unittest.main()
