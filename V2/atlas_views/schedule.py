"""Async MiniWorld inference. The legacy FIFO is available solely as an ablation."""
from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class Options:
    clean: bool
    correction: bool
    dense: bool

ARMS={'original':Options(False,False,False),'cache':Options(True,False,False),
      'velocity':Options(False,True,False),'dense':Options(False,False,True),
      'all':Options(True,True,True)}
ONLINE={'fast':'cache','fine':'cache_velocity','dense':'all'}
def options(mode,online=False):
    if online:mode=ONLINE[mode]
    return Options(True,True,False) if mode=='cache_velocity' else ARMS[mode]

class Velocities:
    def __init__(self):
        self.raw={}
    def apply(self,ci,step,v,dt,last):
        # Record raw (post-CFG) model predictions, never corrected velocities.
        prev=self.raw.pop(ci,None)
        out=v
        if prev is not None:
            old_step,old_v,old_dt=prev
            if step!=old_step+1 or old_v.shape!=v.shape:raise ValueError('nonconsecutive block update')
            ratio=torch.where((old_dt>0)&(dt>0),dt/old_dt.clamp_min(1e-12),0.).clamp(0.,1.5)
            out=v+(.4*ratio)*(v-old_v)
        if not last:self.raw[ci]=(step,v.clone(),dt.clone())
        return out,prev is not None

def initial_noise(seed,n,device):
    if n not in (3,16,31):raise ValueError(n)
    # Generate in time-major order. Share the same noise at the common latent end times.
    gen=torch.Generator(device=device).manual_seed(seed)
    x=torch.randn(31,1,48,16,28,device=device,generator=gen)
    if n==31:return x.permute(1,2,0,3,4).contiguous()
    # 16 frames take every other latent; the 3-frame short shot keeps the same
    # first three, so both horizons share noise at the same times.
    return x[::2][:n].permute(1,2,0,3,4).contiguous()

@torch.no_grad()
def sample(model,start,cond,noise,opt,progress=None):
    net=model.net
    b,c,n,h,w=noise.shape
    size=model.df_chunk_size
    if size!=2 or n>model.trained_num_frames or model.df_ardiff_step!=1 or model.steps!=2:
        raise ValueError('This streaming profile needs chunk=2, two steps, stagger=1 and enough RoPE positions')
    if start.shape!=(b,c,1,h,w) or cond.shape[:2]!=(b,n):raise ValueError('inconsistent condition')
    chunks=(n+size-1)//size
    if chunks<2:raise ValueError('expected a sequence')
    z=noise.clone();z[:,:,:1]=start
    ts,tn,mask=model._build_chunk_sampling_schedule(chunks,torch.device('cpu'),torch.float32,0,model.steps)
    # Avoid a GPU barrier per scalar. At most 31 latent frames, inside the 32-position table.
    windows=model._compute_fifo_valid_intervals(mask,chunks,4)
    cfg=float(model.cfg_scale)>1
    caches=[[None]*net.depth for _ in range(2 if cfg else 1)]
    written=0;num_cached=0
    history=Velocities()
    record=dict(steps=model.steps,chunk=size,delay=1,cfg=model.cfg_scale,shift=model.timestep_shift,
                clean=opt.clean,correction=opt.correction,forwards=0,commits=[],rounds=[],inactive_nonzero_t=0)
    def forward(sl,t,commit):
        nonlocal num_cached
        u=z[:,:,sl];y=cond[:,sl];v=[]
        if num_cached!=sl.start:raise AssertionError('cache position mismatch')
        for branch,past in enumerate(caches):
            target,drop=model._make_uncond(y) if branch else (y,None)
            value,kv=net.forward_with_cache(u,t,target,past_kv_list=past,
                    current_position_offset=num_cached,return_kv=commit,chunk_size=size,cond_drop=drop)
            record['forwards']+=1
            if commit:
                caches[branch]=model._append_kv_cache(past,kv)
            v.append(value)
        return v
    def commit(ci,step):
        nonlocal written,num_cached
        if ci!=written:raise AssertionError('commit out of order')
        sl=slice(ci*size,min(n,(ci+1)*size))
        t=z.new_zeros((b,sl.stop-sl.start))
        forward(sl,t,True)
        record['commits'].append(dict(chunk=ci,round=step,t=0,offset=num_cached,length=t.shape[1]))
        written+=1;num_cached=sl.stop
    for step,row in enumerate(mask.tolist()):
        ids=[i for i,on in enumerate(row) if on]
        if not ids:continue
        if ids!=list(range(ids[0],ids[-1]+1)):raise ValueError('non-contiguous active chunks')
        if opt.clean:
            lo,hi=ids[0],ids[-1]+1
            if lo!=written:raise AssertionError('inactive history leaked into forward')
        else:
            lo,hi=windows[step]
            while written<lo:commit(written,step)
        sl=slice(size*lo,min(n,size*hi))
        tpair=torch.stack((ts[step,lo:hi],tn[step,lo:hi])).repeat_interleave(size,dim=1)[:,:sl.stop-sl.start].clone()
        if lo==0:tpair[:,0]=0.
        stale=[i for i in range(lo,hi) if i<ids[0] and float(ts[step,i])>0]
        record['inactive_nonzero_t']+=len(stale)
        t,t_next=tpair.to(z).unsqueeze(1).expand(-1,b,-1)
        vs=forward(sl,t,False)
        finished=[];corrected=[]
        for ci in ids:
            g=slice(ci*size,min(n,(ci+1)*size))
            local=slice(g.start-sl.start,g.stop-sl.start)
            v=vs[0][:,:,local]
            if cfg:
                u=vs[1][:,:,local]
                scale=model._get_df_action_guidance_scale(t[:,local].mean(1)).view(b,1,1,1,1)
                v=u+scale*(v-u)
            dt=(t[:,local]-t_next[:,local])[:,None,:,None,None]
            last=tn[step,ci].item()==0.
            if opt.correction:
                v,used=history.apply(ci,step,v,dt,last)
                if used:corrected.append(ci)
            # Reconstructing the current frame is never an update, including inside block zero.
            advance=1 if ci==0 else 0
            dest=slice(g.start+advance,g.stop)
            z[:,:,dest]=z[:,:,dest]+dt[:,:,advance:]*v[:,:,advance:]
            if last:finished.append(ci)
        record['rounds'].append(dict(active=ids,window=[lo,hi],finished=finished,
            corrected=corrected,stale=stale,t=tpair[0].tolist(),next_t=tpair[1].tolist()))
        if opt.clean:
            for ci in finished:commit(ci,step)
        if finished and progress is not None:progress(min(n,size*(finished[-1]+1)))
    if history.raw or (opt.clean and (written!=chunks or record['inactive_nonzero_t'])):
        raise AssertionError('unfinished state')
    if not torch.equal(z[:,:,:1],start) or not torch.isfinite(z).all():raise ValueError('invalid latent output')
    return z,record

@torch.no_grad()
def sample_whole(model,start,cond,noise,steps=2,progress=None):
    """Whole-sequence sampler: every latent frame in one forward, `steps` forwards total.

    The streaming profile above spends 17 forwards because it commits clean
    context one chunk at a time. Here the whole sequence is denoised jointly on
    the model's own shift-mapped timestep line, which is the schedule the
    training loss uses. Frame zero stays the clean cutoff latent.
    """
    net=model.net
    b,c,n,h,w=noise.shape
    if start.shape!=(b,c,1,h,w) or cond.shape[:2]!=(b,n):raise ValueError('inconsistent condition')
    if n>model.trained_num_frames:raise ValueError('too many frames for the position table')
    steps=int(steps)
    if steps<1 or steps>16:raise ValueError(steps)
    line=model.shift_timestep(torch.linspace(1.,0.,steps+1,device=noise.device,dtype=torch.float32),
                              model.timestep_shift)
    z=noise.clone();z[:,:,:1]=start
    record=dict(mode='whole',steps=steps,chunk=n,delay=0,cfg=model.cfg_scale,shift=model.timestep_shift,
                clean=True,correction=False,forwards=0,rounds=[])
    for i in range(steps):
        t0,t1=float(line[i]),float(line[i+1])
        if t0==t1:continue
        # Diffusion forcing trains with per-frame timesteps: early frames are
        # cleaner than late ones. Ramp t across the sequence instead of running
        # every frame at the same noise level.
        ramp=torch.arange(n,device=z.device,dtype=z.dtype)/n
        t=(torch.full((b,n),t0,device=z.device,dtype=z.dtype)*ramp).contiguous()
        t[:,0]=0.
        # forward_with_cache accepts any frame count and applies the trained
        # block-causal mask; net.forward() is pinned to the 32-frame table.
        v,_=net.forward_with_cache(z,t,cond,past_kv_list=None,current_position_offset=0,
                                   return_kv=False,chunk_size=model.df_chunk_size)
        record['forwards']+=1
        # Frame zero is the clean context; every later frame integrates its own dt.
        dtf=((t0-t1)*ramp).view(1,1,n,1,1)
        z[:,:,1:]=z[:,:,1:]+dtf[:,:,1:]*v[:,:,1:]
        record['rounds'].append(dict(t=t0,next_t=t1))
        if progress is not None:progress(i+1,steps)
    if not torch.equal(z[:,:,:1],start) or not torch.isfinite(z).all():raise ValueError('invalid latent output')
    return z,record
