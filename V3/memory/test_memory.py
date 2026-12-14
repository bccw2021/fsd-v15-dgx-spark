import unittest,numpy as np,torch
from .bank import chain,rays
from .motion import extrapolate,track
from .loss import sample_grid,geometric,compute

class Tests(unittest.TestCase):
    def test_composition(self):
        k=torch.tensor([[100.,0,415.5],[0,100,127.5],[0,0,1]])
        p=chain(torch.tensor([[100.,0.],[100.,0.]]),torch.tensor([0.,0.]),k)
        self.assertTrue(torch.allclose(p[0,:3,2],torch.tensor([1.,0,0]),atol=1e-6))
        self.assertTrue(torch.allclose(p[0],p[1]@p[1],atol=1e-6))
        p=chain(torch.zeros(3,2),torch.tensor([2.,3.,4.]),k)
        self.assertEqual(p[:,2,3].tolist(),[9.,7.,4.])
    def test_motion(self):
        x=np.arange(1,9)*.1
        self.assertTrue(np.all((extrapolate(1.,x)>0)&(extrapolate(1.,x)<x)))
        self.assertTrue(np.allclose(extrapolate(-1.,x),-extrapolate(1.,x)))
        self.assertIsNone(track(torch.zeros(4,3,256,832),[779,96,831,154,.9],651.,415.5,3.,.1))
    def test_grid(self):
        k=torch.tensor([[650.,0,223.5],[0,650.,127.5],[0,0,1.]])
        g=sample_grid(torch.deg2rad(torch.arange(1,9).float()*3),k)
        self.assertTrue((g[:,128,224,0]>0).all())
        self.assertAlmostEqual(float(g[0,128,224,0]*224),float(np.tan(np.deg2rad(3)+np.arctan(.5/650))*650),places=4)
    def test_geometry(self):
        k=torch.tensor([[650.,0,223.5],[0,650.,127.5],[0,0,1.]])
        ref=torch.rand(1,3,256,448).expand(9,-1,-1,-1)
        moving=torch.zeros_like(ref[:,:1])
        z=torch.zeros(8)
        val,n=geometric(ref,ref,moving,k,z,z)
        self.assertLess(val.item(),1.e-5)
        self.assertGreater(n,5000)
        wrong,_=geometric(ref,ref,moving,k,torch.arange(1,9)*.05,z)
        self.assertGreater(wrong.item(),.05)
        masked,count=geometric(ref,ref,moving+1,k,z,z)
        self.assertEqual((masked.item(),count),(0.,0))
    def test_car_grad(self):
        v=torch.full((9,3,256,448),.15,requires_grad=True)
        k=torch.tensor([[650.,0,223.5],[0,650.,127.5],[0,0,1.]])
        m=torch.zeros(8,256,448,dtype=torch.bool)
        z=torch.zeros(1,16,3,32,56)
        roi=torch.zeros_like(v[:,:1])
        roi[1:,:,50:90,40:80]=1
        val,d=compute(v,torch.zeros_like(v),z,z,dict(outside=m,void=m),
            dict(control_camera_latents_input=torch.zeros(1,24,3,256,448)),roi,k,torch.zeros(8),torch.zeros(8))
        val.backward()
        self.assertTrue(v.grad.isfinite().all())
        self.assertGreater(v.grad[4,0,65,64],v.grad[4,0,65,120])
        self.assertEqual(d['vehicle_pixels'],8*40*40)
