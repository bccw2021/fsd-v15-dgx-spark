"""Synchronized, real-window component timings; no accuracy claims."""
import json
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.depthpro2_uve import DepthPro2UVE
from scripts.navdp_depthpro2_model import DepthProInternWindows,NavDPDepthPro2
from scripts.navdp_intern_data import save_json


def timed(fn,n=5):
    for _ in range(2):fn()
    torch.cuda.synchronize()
    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(n):fn()
    end.record();torch.cuda.synchronize()
    return start.elapsed_time(end)/n


def main():
    torch.set_num_threads(4);torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    run=ROOT/'runs/depthpro2-uve-20261203';data=DepthProInternWindows(run/'smoke-data','train')
    index=next(i for i,(_,s) in enumerate(data.items) if s==7)
    row,start=data.items[index];record=data.records[row]
    def load():
        sample=data[index]
        images=np.stack([np.asarray(Image.open(run/'data'/record['path']/'rgb_contract'/f'{i}.png')) for i in range(8)])
        return sample,images
    tick=time.perf_counter();sample,images=load();read_ms=(time.perf_counter()-tick)*1000
    batch={k:v[None].cuda() for k,v in sample.items() if torch.is_tensor(v)}
    rgb=torch.tensor(images,device='cuda')
    uve=DepthPro2UVE().cuda().eval()
    saved=torch.load(run/'epoch-check/best.pt',map_location='cpu',weights_only=False)
    model=NavDPDepthPro2(**saved['settings']['model']).cuda().eval();model.load_state_dict(saved['model'])
    generator=torch.Generator(device='cuda').manual_seed(17)
    def fused():
        return model.context(batch['rgb']+model.camera_embedding(batch['camera_index'])[:,None,None],batch['depth'],batch['history_valid'])
    def planning(context):
        ctx=context.repeat_interleave(3,0)
        actions=torch.randn(3,24,3,device='cuda',generator=generator)
        model.scheduler.set_timesteps(10,device='cuda')
        for t in model.scheduler.timesteps:
            noise=model.predict_noise(actions,t.expand(3),ctx)
            actions=model.scheduler.step(noise.float(),t,actions,generator=generator).prev_sample
        return model.score(actions,ctx)
    def full():
        online=dict(batch);online['rgb']=uve(rgb)[None]
        return model.sample(online,generator)
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        encoding=timed(lambda:uve(rgb));fusion=timed(fused);context=fused()
        trajectory=timed(lambda:planning(context));total=timed(full)
    result={'device':torch.cuda.get_device_name(),'torch':str(torch.__version__),'cuda':torch.version.cuda,
        'window':sample['token'],'history_frames':8,'cameras':1,'image_hw':[224,224],'candidates':3,'denoising_steps':10,
        'uve_fp32_ms':encoding,'fusion_bf16_ms':fusion,'diffusion_and_scoring_bf16_ms':trajectory,
        'total_gpu_ms':total,'one_host_read_decode_ms':read_ms,'peak_allocated_GiB':torch.cuda.max_memory_allocated()/1024**3,
        'scope':'batch=1; CUDA events synchronized; total GPU excludes host read/decode/transfer; running road training competes for GPU; not isolated real-time certification',
        'weights':'26-update real-window flow-check checkpoint; timing only'}
    save_json(run/'inference-benchmark.json',result);print(json.dumps(result))


if __name__=='__main__':main()
