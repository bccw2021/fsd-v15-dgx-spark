"""Single-stream Depth Pro 2 replay. Four slots per history group, no reused scene state."""
from contextlib import contextmanager
from unittest.mock import patch
import math
import numpy as np
import torch
from scripts.depthpro2_streaming_uve import _full_precision
from V3.common import stamp,digest
from V3.drive import _observed


class Slots:
    """Capture operators, not observations. Slot 0 overwrites the active cache prefix."""
    def __init__(self, encoder, width, need_depth):
        self.encoder=encoder
        self.width=width
        self.depth=need_depth
        self.frames=[]
        self.raw=torch.empty((256,width,3),device=encoder.device,dtype=torch.uint8)

    def compute(self, cache):
        e=self.encoder
        x=self.raw.permute(2,0,1)[None].float()/255.
        taps,grid=e.model.encoder.encode((x-e._mean)/e._std,cache)
        feat=taps[-1].transpose(1,2).reshape(384,*grid).float()
        inverse=e.model.decode_frame(taps,grid)[0,0].float() if self.depth else None
        return feat,inverse

    @torch.no_grad()
    def build(self, images):
        e=self.encoder
        assert e.window==4 and e.model.precision==torch.float32
        stream=torch.cuda.Stream(device=e.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream),_full_precision(e.device):
            for _ in range(2):
                cache=e._cache_factory(4)
                for frame in images:
                    self.raw.copy_(torch.as_tensor(frame))
                    self.compute(cache)
            stream.synchronize()
            self.cache=e._cache_factory(4)
            # timm creates coordinates on the CPU. The fixed rotary table
            # depends on the patch grid and frozen weights only.
            rope=e.model.encoder.rope
            self.position=rope.get_embed(shape=(16,self.width//16))
            for _ in range(4):
                graph=torch.cuda.CUDAGraph()
                with patch.object(rope,"get_embed",lambda shape:self.position),torch.cuda.graph(graph,stream=stream):
                    feat,inv=self.compute(self.cache)
                self.frames.append((graph,feat,inv))
        torch.cuda.current_stream().wait_stream(stream)
        return self

    @torch.no_grad()
    def run(self,slot,rgb,focal):
        if not 0<=slot<4:raise ValueError('wrong group offset')
        raw=torch.as_tensor(rgb)
        if tuple(raw.shape)!=tuple(self.raw.shape) or raw.dtype!=torch.uint8:raise ValueError('camera geometry changed')
        graph,feat,inv=self.frames[slot]
        self.raw.copy_(raw)
        graph.replay()
        # The output buffers are overwritten on replay. Views must not escape.
        f=feat.clone()
        if inv is None:
            if not bool(torch.isfinite(f).all()):raise ValueError('nonfinite encoder result')
            return dict(features=f)
        ok=torch.isfinite(f).all() & torch.isfinite(inv).all() & (inv>=0).all()
        if not bool(ok):raise ValueError('invalid depth or features')
        return dict(features=f,depth_m=focal/(self.width*inv))


def slots(model):
    e=model.ctx.driver.encoder
    if not hasattr(model,'_uve_slots'):
        start=stamp()
        obs,_,wide=_observed(model.cases['tr2'])
        model._uve_slots={k:Slots(e,*k).build(images) for k,images in
             [((448,False),obs['rgb'][:4]),((448,True),obs['rgb'][-4:]),((832,True),wide)]}
        print('UVE graph preparation seconds',stamp()-start,flush=True)
    return model._uve_slots


def fingerprint(rgb,time,scene,focal):
    if not scene or not math.isfinite(time) or not math.isfinite(focal) or focal<=0:
        raise ValueError('missing scene, timestamp or focal length')
    return scene,float(time),float(focal),tuple(rgb.shape),digest(rgb)


class Prefix:
    """One pending cutoff only. All earlier exposures must replay in exactly the same order."""
    def __init__(self):
        self.entries={}
        self.used=set()

    def add(self,group,index,signature,row):
        k=(group,index)
        if k in self.entries:raise ValueError('duplicate observation')
        if index:
            prev=self.entries[group,index-1][0]
            if signature[0]!=prev[0] or signature[2:4]!=prev[2:4] or not 0<signature[1]-prev[1]<=.2000001:
                raise ValueError('broken cache history')
        self.entries[k]=(signature,row)

    def take(self,group,index,signature):
        key=(group,index)
        if key in self.used or (index and (group,index-1) not in self.used):
            raise ValueError('out-of-order use')
        saved,row=self.entries[key]
        if signature!=saved:raise ValueError('different scene, exposure, calibration or pixels')
        self.used.add(key)
        return row


@torch.no_grad()
def ahead(model,key):
    """Isolated pre-cutoff benchmark. No tensors from a completed forecast."""
    graphs=slots(model)
    start=stamp()
    obs,hist,wide=_observed(model.cases[key])
    loaded=stamp()
    pre=Prefix()
    fx=float(obs['K'][0,0])
    consumed=[]
    for i in range(15):
        im,ts=obs['rgb'][i],float(obs['times'][i])
        if ts>=obs['times'][-1]:raise ValueError('past-only warmup')
        tic=stamp()
        row=graphs[448,i>=12].run(i%4,im,fx)
        pre.add(i//4,i%4,fingerprint(im,ts,hist.key,fx),row)
        if i>=12:
            image=wide[i-12]
            extra=graphs[832,True].run(i-12,image,fx)
            pre.add('wide',i-12,fingerprint(image,ts,hist.key,fx),extra)
        consumed.append(stamp()-tic)
    pre.key=hist.key
    pre.final=float(obs['times'][-1])
    pre.receipt=dict(ids=list(map(int,obs['ids'][:-1])),times=obs['times'][:-1].tolist(),
            cutoff_s=pre.final,load_s=loaded-start,work_s=stamp()-loaded,per_frame_s=consumed,
            wide_ids=list(map(int,obs['ids'][-4:-1])))
    return pre


@contextmanager
def apply(model, mode, stats, pre=None):
    if mode=='base':
        if pre is not None:raise ValueError('prefix requires graphs')
        yield
        return
    if mode not in ('graph','full') or (pre and mode!='graph'):raise ValueError(mode)
    graphs=slots(model)
    e=model.ctx.driver.encoder
    reset=e.reset
    group=-1
    current=None
    index=0
    last=None
    stats.update(mode=mode,computed=0,prefix_hits=0,depth_skipped=0)
    def start(scene):
        nonlocal group,current,index,last
        reset(scene)
        current=scene
        index=0
        last=None
        if scene not in ('turn-wide','wide-keyframe'):
            group+=1
            if not 0<=group<4:raise ValueError('unexpected driver history')
    def step(rgb,ts,scene,focal):
        nonlocal index,last
        if current!=scene or not math.isfinite(ts) or not math.isfinite(focal) or focal<=0 or (last is not None and not 0<ts-last<=.2000001):
            raise ValueError('non-causal or discontinuous stream')
        wide=scene in ('turn-wide','wide-keyframe')
        depth=wide or group==3 or mode=='full'
        label='wide' if wide else group
        if index>=4 or (scene=='wide-keyframe' and index):raise ValueError('slot overflow')
        if pre and scene!='wide-keyframe' and (label,index) in pre.entries:
            sig=fingerprint(rgb,ts,pre.key if wide else scene,focal)
            row=pre.take(label,index,sig)
            stats['prefix_hits']+=1
        else:
            if pre and scene!='wide-keyframe':
                if index!=3 or ts!=pre.final or (label,2) not in pre.used:
                    raise ValueError('cannot finish from this prefix')
            row=graphs[832 if wide else 448,depth].run(index,rgb,focal)
            stats['computed']+=1
        if not depth:stats['depth_skipped']+=1
        index+=1
        last=ts
        return row
    try:
        with patch.object(e,'reset',start),patch.object(e,'step',step):
            yield
        if group!=3:raise ValueError('missing observations')
    finally:
        reset('stream-done')
