"""Long-form offline and online engine. No future RGB, trajectory labels or live writer."""
from pathlib import Path
import hashlib,json,sys,time
import numpy as np
import torch
from .inputs import ROOT,RUN,observations,sha
from .geometry import path,pose16,select
from .schedule import options,initial_noise,sample
R=ROOT/'runs'
sys.path[:0]=[str(ROOT/'scripts'),str(R/'v2-motion-opt-20261208/seed')]
from readout import load_refiner, frozen_seed, frozen_old_weights, MAPPER, RIDGE, CHECKPOINT
from V2.model import DEPTH_DIR,MOTION,load_seed_mapper
from depthpro2_streaming_uve import StreamingDepthPro2UVE
from miniworld_runtime import BASE,VAE,setup,load_model,environment
from miniworld_conditioned import inject_uve_conditioner,pack_spatial_condition
sys.path.insert(0,str(R/'v2-pan-atlas-p0-20261209'))
from runtime_p0 import PhaseReader
from network import Detail
from reader import ReaderPose
from pan import PanPose
from . import schedule

def digest(x):
    if torch.is_tensor(x):x=x.detach().contiguous().cpu().numpy()
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def read(p):return json.loads(p.read_text())
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()
def save(p,data):
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(p)
def local(name):
    p=Path(name)
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else p.name

class Engine:
    def __init__(self):
        start=time.perf_counter()
        setup();torch.manual_seed(17);torch.set_num_threads(2)
        from miniworld.vae.codec import load_wan22_vae
        # The pinned V2 loader imports the training base class locally. Use its
        # upstream streaming subclass (same constructor and learned tensors).
        from miniworld.denoiser import DiffusionForcingDenoiser
        from unittest.mock import patch
        with patch("miniworld.denoiser.Denoiser",DiffusionForcingDenoiser):
            self.model,self.config=load_model(32,256,448,checkpointing=False)
        m=self.model
        m.steps=2;m.df_ardiff_step=1;m.cfg_scale=1.
        road=load(MOTION)
        uve=inject_uve_conditioner(m)
        uve.load_state_dict(road['adapter'],strict=True)
        pan=R/'v2-pan-pilot-20261209/training/step-200.pt'
        parent=R/'v2-pan-lamp-yaw-20261209/training/joint/epoch-1.pt'
        for p in (pan,parent):
            if sha(p)!=read(p.with_name('result.json'))['checkpoints'][p.name]:raise ValueError('checkpoint drift')
        pose=PanPose(m.net.pose_encoder)
        pose.residual.load_state_dict(load(pan)['residual'],strict=True)
        m.net.pose_encoder=ReaderPose(pose).cuda()
        self.detail=Detail().cuda();self.phase=PhaseReader().cuda()
        weights=load(parent)
        for comp,name in [(m.net.pose_encoder.reader,'reader'),(self.detail,'detail'),(self.phase,'phase')]:
            comp.load_state_dict(weights[name],strict=True)
        for comp in (m,self.detail,self.phase):comp.eval().requires_grad_(False)
        self.vae=load_wan22_vae({'vae_checkpoint':str(VAE)})
        self.encoder=StreamingDepthPro2UVE(DEPTH_DIR,device='cuda',window=4)
        self.mapper=load_seed_mapper('cuda',MAPPER).eval().requires_grad_(False)
        self.refiner=load_refiner();self.shallow=frozen_old_weights()
        hashes={local(p):sha(p) for p in (pan,parent,BASE,MOTION,VAE,MAPPER,RIDGE,CHECKPOINT,DEPTH_DIR/'model.safetensors')}
        if road['config']['base_sha256']!=hashes[local(BASE)]:raise ValueError('road weight mismatch')
        self.provenance=dict(environment=environment(),weights=hashes,load_s=stamp()-start,
            shift=m.timestep_shift,table_frames=m.trained_num_frames)
        print('Ready',self.provenance['load_s'],flush=True)

    def encode(self,obs):
        early=[];late=[];depth=[];uve=self.encoder
        encode=uve.model.encoder.encode
        def collect(*args,**kw):
            taps,grid=encode(*args,**kw)
            early.append(taps[0].transpose(1,2).reshape(384,16,28).float().contiguous().clone())
            return taps,grid
        uve.model.encoder.encode=collect
        try:
            for j,(image,when) in enumerate(zip(obs['rgb'],obs['times'])):
                if j%4==0:uve.reset('camera')
                r=uve.step(image,float(when),'camera',float(obs['K'][0,0]))
                late.append(r['features']);depth.append(r['depth_m'])
        finally:uve.model.encoder.encode=encode
        e,f,d=map(torch.stack,(early,late,depth))
        base=frozen_seed(e[-1:],f[-1:],self.mapper,self.shallow)
        start=self.refiner(e[-1:],base)
        if not torch.isfinite(start).all():raise ValueError('non-finite V2 start')
        return start,e,f,d

    def condition(self,obs,poses,e,f,d):
        from .detail import detail_condition
        from miniworld.conditioning.poses import downsample_poses_to_latent,compute_ray_encoding
        p=torch.from_numpy(pose16(poses,obs['K'])).cuda()[None]
        n=1+(len(poses)-1)//4
        rays=compute_ray_encoding(downsample_poses_to_latent(p,n),16,28,freq=15,normalize_trans=False)
        # Keep the spatial UVE condition of the cutoff, with no future images.
        feat=f[-1:,None].expand(1,n,-1,-1,-1)
        mask=f.new_ones((1,n,1,16,28))
        packed=pack_spatial_condition(rays,feat,mask)
        # The trained pan residual used three auxiliary coordinates. Preserve their
        # range, with orientation and time normalized over the requested trajectory.
        angle=np.arctan2(poses[:,0,2],poses[:,2,2])
        coords=torch.from_numpy(np.stack([angle[::4]/abs(angle[-1]),np.linspace(0,1,n)],axis=1)).to(f)
        uv=torch.from_numpy(obs['K']).to(f)
        yy,xx=torch.meshgrid(torch.arange(16,device='cuda'),torch.arange(28,device='cuda'),indexing='ij')
        x=(xx*16+7.5-uv[0,2])/uv[0,0];y=(yy*16+7.5-uv[1,2])/uv[1,1]
        a=torch.from_numpy(angle[1:]).to(f)[:,None,None]
        z=a.cos()-x*a.sin();u=(a.cos()*x+a.sin())/z*uv[0,0]+uv[0,2];v=y/z*uv[1,1]+uv[1,2]
        vis=((z>0)&(u>=0)&(u<=447)&(v>=0)&(v<=255)).float().reshape(n-1,4,16,28).mean(1)
        vis=torch.cat([torch.ones_like(vis[:1]),vis])[None,:,None]
        aux,stats=detail_condition(self.model.net.pose_encoder.reader,self.detail,self.phase,
                    e,f,d,obs['times'],poses,obs['K'],speeds=obs.get('speeds'))
        if aux.shape!=(1,n,64,16,28) or aux[:,0].any():raise ValueError('invalid detail output')
        return torch.cat([packed,vis,coords[None,:,:,None,None].expand(1,n,2,16,28),aux],2),stats

    def decode(self,z,progress):
        # Keep the same Wan causal convolutions and features across every latent.
        # Reset once per entire shot. No per-chunk decimation or frame interpolation.
        frames=[];seen=0
        self.vae.decode_stream_begin()
        try:
            for offset in range(0,z.shape[2],2):
                y=self.vae.model.decode_stream_step(z[:,:,offset:offset+2]).float()
                frames.append(y);seen+=y.shape[2]
                if progress:progress(seen,4*(z.shape[2]-1)+1)
        finally:self.vae.decode_stream_end()
        y=torch.cat(frames,2)[0].permute(1,2,3,0)
        if not torch.isfinite(y).all():raise ValueError('invalid decoder output')
        return ((y.clamp(-1,1)+1)*127.5).round().byte().cpu().numpy()

    @torch.no_grad()
    def run(self,source,trajectory,mode,seed,out_dir,progress=None,*,offline=False,reference=False):
        out=Path(out_dir);out.mkdir(exist_ok=True,parents=True)
        opt=options(mode,online=not offline);n=121 if opt.dense else 61
        if progress:progress(0,n)
        torch.cuda.reset_peak_memory_stats()
        t=stamp();obs=observations(source)
        poses=path(trajectory,n);start,e,f,d=self.encode(obs);t1=stamp()
        cond,detail=self.condition(obs,poses,e,f,d)
        noise=initial_noise(seed,(n-1)//4+1,'cuda')
        t2=stamp()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z,trace=sample(self.model,start,cond,noise,opt)
            t3=stamp()
            all_rgb=self.decode(z,progress)
        t4=stamp()
        rgb,indices=select(all_rgb,poses,path(trajectory,61))
        if rgb.shape!=(61,256,448,3):raise ValueError(rgb.shape)
        np.save(out/'rgb.npy',rgb);np.save(out/'poses.npy',poses[indices]);np.save(out/'K.npy',obs['K'])
        if offline:
            np.save(out/'internal_poses.npy',poses)
            if opt.dense:np.save(out/'internal.npy',all_rgb)
        t5=stamp()
        times=dict(input_depth_start=t1-t,conditioning=t2-t1,sampler=t3-t2,wan=t4-t3,
                   select_and_save=t5-t4,compute=t4-t,total=t5-t)
        result=dict(source=source if source in ('day','night','nuscenes') else 'user-image',mode=mode,trajectory=trajectory,
            seed=seed,internal=n,indices=indices.tolist(),fps=10,internal_hz=(n-1)//6,frames=61,
            first_last_s=6.,seconds=times,peak_GiB=torch.cuda.max_memory_allocated()/2**30,
            trace=trace,detail=detail,history=len(e),input_sha=digest(obs['rgb']),start_sha=digest(start),
            pose_sha=digest(poses[indices]),feature_sha=digest(f),condition_sha=digest(cond),
            shared_noise_sha=digest(noise[:,:,::2] if opt.dense else noise),noise_sha=digest(noise),
            latent_sha=digest(z),rgb_sha=digest(rgb),internal_sha=digest(all_rgb))
        if reference:
            # Independent check of the legacy FIFO against the actual pinned upstream sampler.
            latent=noise.new_zeros(noise.shape);latent[:,:,:1]=start
            with torch.autocast('cuda',dtype=torch.bfloat16):
                old=self.model.generate_eval_latents_streaming(latent,cond,z.shape[2],history_len=1,
                     max_cache_chunks=12,inflight_chunks=4,noise=noise)
            result['reference']=dict(max_abs=float((old-z).abs().max()),equal=torch.equal(old,z),sha=digest(old))
            if not torch.equal(old,z):raise RuntimeError(result['reference'])
        save(out/'result.json',result)
        return result
