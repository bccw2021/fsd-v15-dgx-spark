"""Long-form offline and online engine. No future RGB, trajectory labels or live writer."""
from pathlib import Path
import hashlib,json,os,sys,time
import numpy as np
import torch
from .inputs import ROOT,RUN,observations,sha,speed_age
from .geometry import UNITS_PER_METRE, cutoff_speed, path,pose16,select
from .schedule import options,initial_noise,sample,sample_whole
from .driver_link import driver_history, predict_shared, road_source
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

class Marks:
    """Per-module GPU timing. Each span syncs on entry and exit.

    Only reads the clock; it never touches tensors, so outputs are unchanged.
    """
    def __init__(self):self.rows={}
    def reset(self):self.rows={}
    def __call__(self,name):return Span(self,name)
    def summary(self):
        return {k:dict(calls=len(v),seconds=sum(v)) for k,v in sorted(self.rows.items())}
class Span:
    def __init__(self,marks,name):self.marks=marks;self.name=name
    def __enter__(self):self.start=stamp();return self
    def __exit__(self,*exc):self.marks.rows.setdefault(self.name,[]).append(stamp()-self.start)

class Engine:
    def __init__(self, *, enable_driver=False):
        start=time.perf_counter()
        setup();torch.manual_seed(17);torch.set_num_threads(2)
        self.marks=Marks()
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
        # cuDNN converts every conv to NHWC and back on this GPU, which cost 0.55 s
        # of a 5.2 s decode. Keeping the convolutions in channels_last removes that
        # round trip. Measured against real footage: SSIM -0.0009, PSNR -0.007 dB,
        # both inside the POLICY tolerances (see runs/v2-latency-20261211).
        for module in self.vae.model.modules():
            if isinstance(module,torch.nn.Conv3d):module.to(memory_format=torch.channels_last_3d)
            elif isinstance(module,torch.nn.Conv2d):module.to(memory_format=torch.channels_last)
        # The decoder is memory bound: 54% of its time is elementwise work and
        # 10.6% layout conversion (runs/v2-latency-20261211/probe/kernels.json).
        # Compiling it removes the per-call Python and kernel-launch overhead and
        # fuses the elementwise chain: 4.63 -> 2.72 s for eight calls. Measured
        # against real footage on the 23-window dev set: SSIM -0.00086,
        # PSNR -0.006 dB, both inside the POLICY tolerances.
        # V2_COMPILE=0 keeps the eager path so the two can be compared in one process.
        self.compiled=os.environ.get('V2_COMPILE','1')=='1'
        self.compiled_sampler=os.environ.get('V2_COMPILE_SAMPLER','1')=='1'
        if self.compiled or self.compiled_sampler:
            torch._dynamo.config.force_parameter_static_shapes=False
            torch._dynamo.config.cache_size_limit=64
            if hasattr(torch._dynamo.config,'recompile_limit'):torch._dynamo.config.recompile_limit=64
            # current_position_offset is a Python int. Dynamo specializes ints by
            # value by default, so every cache length rebuilt the graph: 386 s of
            # the first shot against 3.1 s of work. Without int specialization the
            # first shot costs 97 s and steady state is unchanged (2.13 vs 2.09 s).
            torch._dynamo.config.specialize_int=False
        if self.compiled:
            self.vae.model.decode_stream_step=torch.compile(self.vae.model.decode_stream_step,dynamic=True)
        if self.compiled_sampler:
            # Same finding as the decoder: the denoiser is memory bound (44% of the
            # 3.03 s is elementwise work). Compiled and gated on real footage:
            # SSIM +0.00158, PSNR +0.021 dB, 19 of 23 windows better; 3.11 -> 2.09 s.
            self.model.net.forward_with_cache=torch.compile(self.model.net.forward_with_cache,dynamic=True)
            # Warm with the shapes of a 61-frame fast shot: 16 latent frames,
            # 48 channels, 16x28 latent grid, 1172 condition channels.
            warm_start=torch.zeros((1,self.vae.model.z_dim,1,16,28),device='cuda')
            warm_cond=torch.zeros((1,16,1172,16,28),device='cuda')
            warm_noise=torch.zeros((1,self.vae.model.z_dim,16,16,28),device='cuda')
            # run() calls the sampler under bf16 autocast. Warming outside it builds
            # a float32 graph that the first real shot cannot use: measured 462 s
            # instead of 5.6 s, with dynamo recompiling inside the job.
            with torch.autocast('cuda',dtype=torch.bfloat16):
                sample(self.model,warm_start,warm_cond,warm_noise,options('fast',online=True))
        self.encoder=StreamingDepthPro2UVE(DEPTH_DIR,device='cuda',window=4)
        self.mapper=load_seed_mapper('cuda',MAPPER).eval().requires_grad_(False)
        self.refiner=load_refiner();self.shallow=frozen_old_weights()
        self.driver=None
        self.encoder_calls=0
        if enable_driver:
            from V2.shared_driver import SharedDriver
            self.driver=SharedDriver()
        hashes={local(p):sha(p) for p in (pan,parent,BASE,MOTION,VAE,MAPPER,RIDGE,CHECKPOINT,DEPTH_DIR/'model.safetensors')}
        if road['config']['base_sha256']!=hashes[local(BASE)]:raise ValueError('road weight mismatch')
        if self.driver:
            if hashes[local(DEPTH_DIR/'model.safetensors')]!=self.driver.identity['encoder_weights_sha256']:
                raise ValueError('Driver and generator encoder weights differ')
            hashes[local(self.driver.identity['checkpoint'])]=self.driver.identity['checkpoint_sha256']
            hashes['V2/training/driver/calibration.pt']=self.driver.calibration_sha256
        # Compiling the sampler evicts the decoder's compiled graph, and the graph
        # needs two passes before it sticks: measured 103 s, then 94.8 s, then 2.7 s
        # for the same latent. Warm the whole 16-frame shot repeatedly and stop when
        # a pass is fast, so a miss shows up at load instead of inside the first job.
        warm_s=None
        if self.compiled:
            warm=torch.zeros((1,self.vae.model.z_dim,16,16,28),device='cuda',dtype=torch.float32)
            passes=[]
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                for _ in range(4):
                    begin=stamp()
                    self.decode(warm,None,8)
                    passes.append(stamp()-begin)
                    if passes[-1]<10.:break
            warm_s=passes[-1]
            print('Decoder warm passes',[round(p,1) for p in passes],flush=True)
            if warm_s>10.:print('WARNING decoder warm miss',round(warm_s,1),'s',flush=True)
        self.provenance=dict(environment=environment(),weights=hashes,load_s=stamp()-start,
            shift=m.timestep_shift,table_frames=m.trained_num_frames,compile_decode=self.compiled,
            compile_sampler=self.compiled_sampler,decode_warm_s=warm_s)
        print('Ready',self.provenance['load_s'],flush=True)

    def encode(self,obs,*,shared=None):
        early=[];late=[];depth=[];uve=self.encoder
        encode=uve.model.encoder.encode
        def collect(*args,**kw):
            taps,grid=encode(*args,**kw)
            self.encoder_calls+=1
            if shared is not None:shared['calls'].append(self.encoder_calls)
            early.append(taps[0].transpose(1,2).reshape(384,16,28).float().contiguous().clone())
            return taps,grid
        uve.model.encoder.encode=collect
        try:
            for j,(image,when) in enumerate(zip(obs['rgb'],obs['times'])):
                if j%4==0:uve.reset('camera')
                with self.marks('depthpro'):
                    r=uve.step(image,float(when),'camera',float(obs['K'][0,0]))
                late.append(r['features']);depth.append(r['depth_m'])
                if shared is not None and j%4==3:
                    shared['groups'].append(r['features'].unsqueeze(0))
        finally:uve.model.encoder.encode=encode
        e,f,d=map(torch.stack,(early,late,depth))
        anchor=f[-1:] if shared is None else shared['groups'][-1]
        if shared is not None:
            if not torch.equal(anchor,f[-1:]):raise RuntimeError('Cutoff feature drift')
            shared['anchor']=anchor
        with self.marks('seed'):
            base=frozen_seed(e[-1:],anchor,self.mapper,self.shallow)
        with self.marks('refiner'):
            start=self.refiner(e[-1:],base)
        if not torch.isfinite(start).all():raise ValueError('non-finite V2 start')
        return start,e,f,d

    def condition(self,obs,poses,e,f,d,*,anchor=None,road_only=False):
        from .detail import detail_condition
        from miniworld.conditioning.poses import downsample_poses_to_latent,compute_ray_encoding
        p=torch.from_numpy(pose16(poses,obs['K'])).cuda()[None]
        n=1+(len(poses)-1)//4
        rays=compute_ray_encoding(downsample_poses_to_latent(p,n),16,28,freq=15,normalize_trans=False)
        # Keep the spatial UVE condition of the cutoff, with no future images.
        feat=(anchor if anchor is not None else f[-1:])[:,None].expand(1,n,-1,-1,-1)
        mask=f.new_ones((1,n,1,16,28))
        packed=pack_spatial_condition(rays,feat,mask)
        if road_only or np.all(poses[:, :3, :3] == np.eye(3)):
            # No yaw for a forward/parked camera. Keep the compiled 1172 channels.
            # Zero yaw gates PanPose off. The reader output projection is bias-free.
            # Keep the forward-motion rays and the full road UVE condition intact.
            aux = packed.new_zeros(1,n,67,16,28)
            return torch.cat([packed,aux],2), dict(
                internal_frames=len(poses), source_frames=len(e),
                readout='road UVE + selected driver rays; pan residual disabled' if road_only else
                        'road UVE + straight camera rays; yaw and turn detail disabled')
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
        with self.marks('detail'):
            aux,stats=detail_condition(self.model.net.pose_encoder.reader,self.detail,self.phase,
                        e,f,d,obs['times'],poses,obs['K'],speeds=obs.get('speeds'))
        if aux.shape!=(1,n,64,16,28) or aux[:,0].any():raise ValueError('invalid detail output')
        return torch.cat([packed,vis,coords[None,:,:,None,None].expand(1,n,2,16,28),aux],2),stats

    def decode(self,z,progress,calls=None):
        # Keep the same Wan causal convolutions and features across every latent.
        # Reset once per entire shot. No per-chunk decimation or frame interpolation.
        # `calls` only groups the frames; the decoder still runs one frame at a time.
        step=2 if calls is None else max(1,-(-z.shape[2]//int(calls)))
        frames=[];seen=0
        self.vae.decode_stream_begin()
        try:
            for offset in range(0,z.shape[2],step):
                with self.marks('vae'):
                    y=self.vae.model.decode_stream_step(z[:,:,offset:offset+step]).float()
                frames.append(y);seen+=y.shape[2]
                if progress:progress(seen,4*(z.shape[2]-1)+1)
        finally:self.vae.decode_stream_end()
        y=torch.cat(frames,2)[0].permute(1,2,3,0)
        if not torch.isfinite(y).all():raise ValueError('invalid decoder output')
        return ((y.clamp(-1,1)+1)*127.5).round().byte().cpu().numpy()

    @torch.no_grad()
    def run(self,source,trajectory,mode,seed,out_dir,progress=None,*,offline=False,reference=False,
            forwards=None,decode_calls=None,history=None,frames=None,with_driver=None):
        out=Path(out_dir);out.mkdir(exist_ok=True,parents=True)
        opt=options(mode,online=not offline)
        # frames is the number of output frames: 61 for the 6 s shot, 9 for 0.8 s.
        frames=61 if frames is None else int(frames)
        if frames not in (9,61):raise ValueError(f'unsupported output frames {frames}')
        if opt.dense and frames!=61:raise ValueError('the dense arm only covers the 61-frame path')
        n=121 if opt.dense else frames
        if progress:progress(0,n)
        torch.cuda.reset_peak_memory_stats();self.marks.reset()
        t=stamp();full=obs=observations(source)
        driving=trajectory in ('driver','driver_stable','driver_fixed','driver_head','driver_joint','driver_joint_base')
        want_driver=self.driver is not None if with_driver is None else with_driver
        if driving and (not want_driver or not road_source(source) or frames!=9):
            raise ValueError('驾驶首选仅支持含完整历史车速的 0.8 秒道路片段。')
        shared=pred=None
        if want_driver and road_source(source):
            try:
                hist=driver_history(source,full)
                shared=dict(groups=[],calls=[])
            except (OSError,KeyError,ValueError) as exc:
                save(out/'driver.json',dict(available=False,reason=str(exc),at=time.time()))
                if driving:raise
        if history is not None:
            # Keep the most recent frames: the cutoff and its immediate past.
            history=int(history)
            if history not in (1,4,8,16):raise ValueError(f'unsupported history length {history}')
            # A still source (one uploaded image, or the nuScenes sample) cannot supply
            # four frames. Use the frames it has instead of rejecting the job; the
            # result records the count actually used in history=len(e).
            history=min(history,len(obs['rgb']))
            obs={k:(v[-history:] if k in ('rgb','times','speeds','ids') else v) for k,v in obs.items()}
        speed = cutoff_speed(obs) if trajectory == 'straight' else None
        age = speed_age(source,obs) if speed is not None else None
        start,e,f,d=self.encode(full if shared else obs,shared=shared)
        if shared:
            # Keep the original visual history and turn reader unchanged.
            count=len(obs['rgb'])
            e,f,d=e[-count:],f[-count:],d[-count:]
            try:
                with self.marks('driver'):
                    pred=predict_shared(self.driver,hist,shared['groups'],shared['calls'],
                                        shared['anchor'],seed)
            except Exception as exc:
                save(out/'driver.json',dict(available=False,reason=str(exc)[:240],at=time.time()))
                if driving:raise
        if driving:
            from .driver_camera import driver_poses
            try:
                if trajectory in ('driver_joint','driver_joint_base'):
                    from .joint import joint_prediction
                    with self.marks('joint_driver'):
                        pred,poses=joint_prediction(pred,full)
                else:
                    poses,pred['camera']=driver_poses(pred,n)
                if trajectory == 'driver_head':
                    from .heading import predict_heading, camera_with_heading
                    with self.marks('heading_head'):
                        pred['heading']=predict_heading(pred,full)
                        poses,pred['camera']=camera_with_heading(poses,pred['camera'],pred['heading'])
                elif trajectory in ('driver_stable','driver_fixed'):
                    from .stable_yaw import orient
                    with self.marks('heading'):
                        poses,pred['camera']=orient(poses,pred['camera'],pred,full,trajectory)
                base=poses.copy()
            except Exception:
                save(out/'driver.json',dict(**pred,at=time.time()))
                raise
        else:
            poses=path(trajectory,n,speed_mps=speed)
        if pred:
            save(out/'driver.json',dict(**pred,at=time.time()))
        t1=stamp()
        if shared:
            cond,detail=self.condition(obs,poses,e,f,d,anchor=shared['anchor'],road_only=driving)
        else:
            cond,detail=self.condition(obs,poses,e,f,d)
        if trajectory == 'driver_joint':
            from .ray_adapter import adapt_camera
            with self.marks('camera_adapter'):
                cond,detail['camera_adapter']=adapt_camera(cond,poses,obs['K'])
        if pred:
            # The last 67 channels are turn auxiliaries, preceded by the UVE mask.
            visual=cond[:,:,-(67+1+384):-(67+1)]
            if not torch.equal(visual,shared['anchor'][:,None].expand_as(visual)):
                raise RuntimeError('MiniWorld condition does not match the driver cutoff')
        noise=initial_noise(seed,(n-1)//4+1,'cuda')
        t2=stamp()
        net=self.model.net;forward=net.forward_with_cache;marks=self.marks
        def timed_forward(*args,**kwargs):
            begin=stamp()
            try:return forward(*args,**kwargs)
            finally:marks.rows.setdefault('sampler.forward',[]).append(stamp()-begin)
        net.forward_with_cache=timed_forward
        try:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                # forwards=None keeps the streaming profile; an integer switches to
                # the whole-sequence sampler with that many forwards.
                if forwards is None:z,trace=sample(self.model,start,cond,noise,opt)
                else:z,trace=sample_whole(self.model,start,cond,noise,forwards)
                t3=stamp()
                all_rgb=self.decode(z,progress,decode_calls)
        finally:net.forward_with_cache=forward
        t4=stamp()
        if not driving:
            base=path(trajectory,frames,speed_mps=speed)
        rgb,indices=select(all_rgb,poses,base)
        if rgb.shape!=(frames,256,448,3):raise ValueError(f'rgb {tuple(rgb.shape)} != {(frames,256,448,3)}')
        np.save(out/'rgb.npy',rgb);np.save(out/'poses.npy',poses[indices]);np.save(out/'K.npy',obs['K'])
        if offline:
            np.save(out/'internal_poses.npy',poses)
            if opt.dense:np.save(out/'internal.npy',all_rgb)
        t5=stamp()
        times=dict(input_depth_start=t1-t,conditioning=t2-t1,sampler=t3-t2,wan=t4-t3,
                   select_and_save=t5-t4,compute=t4-t,total=t5-t,
                   modules=self.marks.summary())
        result=dict(source=source if road_source(source) or source=='nuscenes' else 'user-image',mode=mode,trajectory=trajectory,
            seed=seed,internal=n,indices=indices.tolist(),fps=10,internal_hz=10*(n-1)//(frames-1),frames=frames,
            first_last_s=(frames-1)/10.,forwards=forwards,decode_calls=decode_calls,
            seconds=times,peak_GiB=torch.cuda.max_memory_allocated()/2**30,
            trace=trace,detail=detail,history=len(e),input_sha=digest(obs['rgb']),start_sha=digest(start),
            pose_sha=digest(poses[indices]),feature_sha=digest(f),condition_sha=digest(cond),
            shared_noise_sha=digest(noise[:,:,::2] if opt.dense else noise),noise_sha=digest(noise),
            latent_sha=digest(z),rgb_sha=digest(rgb),internal_sha=digest(all_rgb))
        if pred:
            result['shared_feature_trace']=dict(**pred['shared'],packed_verified=True,
                consumers=['RoadNavDP','V2 seed','MiniWorld visual condition'],
                video_history=len(e),driver_history=len(hist.ids),controls_camera=driving,
                driver_sha=sha(out/'driver.json'))
        if speed is not None:
            result['straight']=dict(speed_mps=speed, speed_age_s=age, distance_m=speed*(frames-1)/10.,
                                    units_per_metre=UNITS_PER_METRE, cutoff_frame=int(obs['ids'][-1]),
                                    assumption='constant cutoff CAN speed, zero yaw')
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
