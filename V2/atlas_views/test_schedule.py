"""Small CPU regressions. Uses the exact pinned schedule helpers, no substitute weights."""
import ast,contextlib,io,unittest
from pathlib import Path
import numpy as np
import torch
from .geometry import path,pose16,select,PATHS
from .inputs import default_K,ROOT
from .schedule import sample,initial_noise,Velocities,ARMS,options
from types import SimpleNamespace

def tiny():
    # Avoid importing the GPU-only attention package for CPU scheduler tests.
    src=ROOT/'source/MiniWorld/miniworld/denoiser.py'
    tree=ast.parse(src.read_text())
    classes=[c for c in tree.body if isinstance(c,ast.ClassDef) and c.name in ('Denoiser','DiffusionForcingDenoiser')]
    env={'torch':torch,'nn':torch.nn,'_print0':lambda *args:None}
    exec(compile(ast.Module([tree.body[0],*classes],type_ignores=[]),str(src),'exec'),env)
    class Net(torch.nn.Module):
        depth=1
        use_abs_pos=False
        x_embedder=SimpleNamespace(patch_size=(1,1,1),input_size=(32,1,1))
        feat_rope=None
        def __init__(self):
            super().__init__();self.events=[]
        def forward_with_cache(self,x,t,y,past_kv_list,current_position_offset,return_kv,chunk_size,cond_drop=None):
            kv=past_kv_list[0]
            n=0 if kv is None else kv[0].shape[-2]
            assert current_position_offset==n
            self.events.append((n,t.clone(),return_kv,x.clone(),y.clone()))
            v=.1*x+torch.sin(t[:,None,:,None,None]*2.2)+y.transpose(1,2)
            k=x.flatten(3)
            return v,[(k,k)] if return_kv else None
    cls=env['DiffusionForcingDenoiser']
    m=cls.__new__(cls);torch.nn.Module.__init__(m)
    m.net=Net();m.steps=2;m.df_chunk_size=2;m.df_ardiff_step=1;m.cfg_scale=1.
    m.trained_num_frames=32;m.timestep_shift=2.667
    m.cfg_interval_min=0.;m.cfg_interval_max=1.;m.use_model_null_cfg=False
    return m
def inputs(n):
    return torch.tensor([3.]).view(1,1,1,1,1),torch.arange(n).view(1,n,1,1,1).float()*.2,torch.linspace(-.8,.8,n).view(1,1,n,1,1)
class Test(unittest.TestCase):
    def test_locked_geometry(self):
        for name in PATHS:
            poses=path(name,121);base=path(name,61)
            rgb=np.arange(121,dtype='u1')
            frames,idx=select(rgb,poses,base)
            np.testing.assert_array_equal(frames,np.arange(0,121,2))
            self.assertRaises(ValueError,select,rgb[:-1],poses,base)
            R=poses[:,:3,:3]
            np.testing.assert_allclose(np.linalg.det(R),1,atol=1e-12)
            target=30 if 'pan' in name else 60
            angle=np.rad2deg(np.arctan2(R[:,0,2],R[:,2,2]))
            right=1 if name.endswith('right') else -1
            np.testing.assert_allclose(np.diff(angle),target/120*right*(1 if 'pan' in name else -1),atol=1e-10)
            packet=pose16(poses,default_K());rt=packet[:,4:].reshape(-1,3,4)
            np.testing.assert_allclose(rt[:,:,:3],R.transpose(0,2,1),atol=1e-7)
            np.testing.assert_allclose(np.einsum('nij,nj->ni',rt,poses[:,:,3]),0,atol=1e-7)
            self.assertTrue(np.all(packet[:,:4]==packet[0,:4]))
            if 'orbit' in name:np.testing.assert_allclose(poses[:,:3,3]+R[:,:,2],np.tile([0.,0.,1.],(121,1)),atol=1e-12)
    def test_alignment(self):
        a=initial_noise(17,16,'cpu');b=initial_noise(17,31,'cpu')
        self.assertTrue(torch.equal(a,b[:,:,::2]))
        self.assertFalse(torch.equal(b[:,:,1],b[:,:,2]))
        self.assertFalse(torch.equal(a,initial_noise(18,16,'cpu')))
    def test_original_parity(self):
        for n in [16,31]:
            for cfg in [1.,2.]:
                m=tiny();m.cfg_scale=cfg
                start,c,z=inputs(n);lat=z.clone();lat[:,:,:1]=start
                reference=m.generate_eval_latents_streaming(lat,c,n,history_len=1,max_cache_chunks=12,inflight_chunks=4,noise=z)
                old,meta=sample(m,start,c,z,ARMS['original'])
                self.assertTrue(torch.equal(old,reference))
                self.assertGreater(meta['inactive_nonzero_t'],0)
    def test_clean_only_and_cfg(self):
        for n in [16,31,3,5]:
            for cfg in [1.,2.]:
                m=tiny();m.cfg_scale=cfg
                start,c,z=inputs(n)
                out,r=sample(m,start,c,z,ARMS['all'])
                self.assertTrue(torch.equal(start,out[:,:,:1]))
                self.assertEqual([s['chunk'] for s in r['commits']],list(range((n+1)//2)))
                self.assertEqual(r['inactive_nonzero_t'],0)
                self.assertEqual(sum(len(e['corrected']) for e in r['rounds']),(n+1)//2)
                for e in r['rounds']:self.assertEqual(e['active'],list(range(*e['window'])))
                for offset,t,write,x,y in m.net.events:
                    if write:
                        self.assertFalse(t.any())
                        self.assertTrue(torch.equal(x,out[:,:,offset:offset+x.shape[2]]))
                    else:
                        self.assertTrue((t[:,int(offset==0):]>0).all())
                self.assertEqual(sum(a[2] for a in m.net.events),len(r['commits'])*int(cfg))
    def test_correction(self):
        m=Velocities()
        for i,x in [(4,12.),(5,200.)]:
            v=torch.tensor([x],dtype=torch.float64)
            self.assertTrue(torch.equal(m.apply(i,0,v,torch.tensor([.1]),False)[0],v))
        self.assertAlmostEqual(m.apply(4,1,torch.tensor([15.]),torch.tensor([.9]),True)[0].item(),16.8,places=5)
        self.assertAlmostEqual(m.apply(5,1,torch.tensor([203.],dtype=torch.float64),torch.tensor([.05]),True)[0].item(),203.6,places=5)
        self.assertFalse(m.raw)
    def test_modes(self):
        self.assertEqual(options('fast',True),ARMS['cache'])
        self.assertTrue(options('fine',True).correction)
        self.assertFalse(options('fine',True).dense)
        self.assertEqual(options('dense',True),ARMS['all'])
        self.assertFalse(options('dense').clean)
if __name__=='__main__':unittest.main()
