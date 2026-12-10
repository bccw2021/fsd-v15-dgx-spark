"""Measure a genuine one-UVE/two-branch forward, without disturbing GPU jobs."""
import argparse
from pathlib import Path
import resource
import sys
import time
import numpy as np
from PIL import Image
import torch
from torch.utils.data import default_collate

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.depthpro2_uve import DepthPro2UVE
from scripts.navdp_depthpro2_model import NavDPDepthPro2
from scripts.navdp_intern_data import CAMERAS,save_json,digest
from scripts.reality_data import RealityPairs
from scripts.reality_model import VisualGenerator
from scripts.export_reality_view import planner_input,png
from scripts.evaluate_reality import uint8_rgb


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--planner',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    torch.set_num_threads(4);data=RealityPairs(args.data,'val');index=next(i for i,(r,c,f) in enumerate(data.items) if r==0 and c==0 and f==1)
    ri,c,f=data.items[index];record=data.records[ri];batch=default_collate([data[index]])
    frame_path=Path(record['features'][CAMERAS[c]]['path']).parent/'rgb_contract'/f'{f}.png'
    rgb=torch.from_numpy(np.array(Image.open(frame_path)))[None]
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=False);cfg=state['config']
    visual=VisualGenerator(cfg['kind'],cfg['width']).eval();visual.load_state_dict(state['model'])
    ns=torch.load(args.planner,map_location='cpu',weights_only=False);planner=NavDPDepthPro2(**ns['settings']['model']).eval();planner.load_state_dict(ns['model'])
    nav=planner_input(data,ri,c,f,'cpu');uve=DepthPro2UVE().eval();times=[];calls=[]
    args.output.mkdir(parents=True,exist_ok=True)
    for repeat in range(4):
        encoder_calls=[0]
        def count(*_):encoder_calls[0]+=1
        hook=uve.register_forward_hook(count)
        phases={}
        context=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],record_shapes=True,profile_memory=True) if repeat==3 else None
        if context:context.__enter__()
        with torch.no_grad():
            start=time.perf_counter()
            with torch.profiler.record_function('shared_UVE_once'):
                tokens,taps,shape=uve(rgb,return_taps=True)
            phases['UVE_encode_ms']=(time.perf_counter()-start)*1000
            shared=tokens.half().float();nav['rgb'][0,-1]=shared[0]
            start=time.perf_counter()
            with torch.profiler.record_function('visual_sampling_20_steps'):
                prediction=visual.sample(shared,batch['geometry'],batch['view'],torch.Generator().manual_seed(317),20)
            phases['visual_sampling_ms']=(time.perf_counter()-start)*1000
            start=time.perf_counter()
            with torch.profiler.record_function('NavDP_trajectory'):
                planner.sample(nav,torch.Generator().manual_seed(817))
            phases['planner_ms']=(time.perf_counter()-start)*1000
            start=time.perf_counter()
            with torch.profiler.record_function('PNG_encode'):
                png(uint8_rgb(prediction[0].numpy().transpose(1,2,0)))
            phases['PNG_ms']=(time.perf_counter()-start)*1000
            relative_rms=float(((tokens-batch['features']).square().mean()/(batch['features'].square().mean()+1e-12)).sqrt())
        if context:
            context.__exit__(None,None,None);context.export_chrome_trace(str(args.output/'cpu-trace.json'))
            (args.output/'cpu-profile.txt').write_text(context.key_averages().table(sort_by='self_cpu_time_total',row_limit=25))
        hook.remove();calls.append(encoder_calls[0])
        if repeat in [1,2]:times.append(phases)
    if calls!=[1]*4:raise AssertionError('Encoder was called more than once per shared forward')
    if relative_rms>.002:raise AssertionError('Recomputed UVE tokens differ from cache')
    result={'device':'CPU, DGX Spark, four PyTorch threads','warmups':1,'unprofiled_measurements':2,
        'phases':{k:{'mean_ms':float(np.mean([x[k] for x in times])),'p95_ms':float(np.quantile([x[k] for x in times],.95))} for k in times[0]},
        'process_peak_RSS_GiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
        'encoder_calls_per_forward':calls,'recomputed_vs_GPU_FP16_cache_relative_RMS':relative_rms,
        'token':data.token(index),'RGB_contract_sha256':digest(frame_path),'UVE_weight_sha256':uve.signature()['weights_sha256'],
        'feature_grid':8,'native_grid':list(shape),'torch':torch.__version__,'numpy':np.__version__,
        'scope':'single frame with history reset; excludes disk reads, display queue, browser image decode; CPU measurements are not GPU estimates',
        'GPU_timing':'not measured; existing GPU queue retained','pixel_decoder':'included in visual sampling; no latent autoencoder',
        'condition_fusion':'included in visual sampling; operators available in profiler trace','depth_supervision':'unchanged; no training'}
    save_json(args.output/'summary.json',result);print(result)


if __name__=='__main__':main()
