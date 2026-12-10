"""Old-development-only codec/sampler diagnostics; no fresh test data loaded."""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
import shlex
import sys
import time
import numpy as np
import torch
from miniworld_runtime import ROOT, VAE, setup, environment, sha256, write_json
from run_miniworld_motion import inventory, load_samples
from evaluate_miniworld_motion import MotionEngine, contact
from evaluate_miniworld_expanded import score_prediction, sample_seed, tensor_digest
from miniworld_motion_condition import condition_for_motion


def rgb8(video):
    return ((video[0].permute(1,2,3,0).clamp(-1,1)+1)*127.5).round().byte().cpu().numpy()


@torch.inference_mode()
def generate(engine, sample, steps, cfg, scale):
    from miniworld_sequential import sample_sequential
    from miniworld.vae.codec import StreamingVAEDecoder
    engine.activate('motion')
    condition, meta=condition_for_motion(sample,rollout_frames=3,units_per_meter=scale)
    noise=torch.randn((1,48,3,16,28),device='cuda',generator=torch.Generator(device='cuda').manual_seed(sample_seed(sample['sample_id'],17)))
    decoder=StreamingVAEDecoder(engine.vae); pieces=[]; times=[]
    def on_chunk(z, record):
        torch.cuda.synchronize(); start=time.perf_counter()
        pieces.append(decoder.step(z))
        torch.cuda.synchronize(); times.append(time.perf_counter()-start)
    decoder.begin(); torch.cuda.synchronize(); start=time.perf_counter()
    try:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            result=sample_sequential(engine.model.net,sample['initial_latent'].cuda(),condition,steps=steps,cfg_scale=cfg,noise=noise,timestep_shift=engine.model.timestep_shift,on_chunk=on_chunk)
    finally: decoder.end()
    torch.cuda.synchronize()
    return rgb8(torch.cat(pieces,2)),result.latents.detach(),dict(generation_seconds=time.perf_counter()-start,decode_seconds=times,noise_sha256=tensor_digest(noise),condition_metadata=meta,steps=steps,cfg=cfg,scale=scale)


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=str,default='runs/miniworld-optimize-20261207/diagnostics');args=parser.parse_args()
    setup()
    from miniworld.vae.codec import vae_encode, vae_decode
    old=ROOT/'runs/miniworld-motion-20261207';out=ROOT/args.out
    out.mkdir(parents=True,exist_ok=True)
    if (out/'plan.json').exists(): raise FileExistsError('Preserve prior diagnostic; use a new output directory')
    inv=inventory(old);all_dev=load_samples(old,inv,{'dev'})
    first={}
    for sample in sorted(all_dev,key=lambda s:s['sample_id']): first.setdefault(sample['route'],sample)
    samples=list(first.values())
    plan=dict(scope='previously seen development only; codec oracle uses target labels solely to measure reconstruction ceiling',samples=[{k:s[k] for k in ('sample_id','route','partition')} for s in samples],source_sha256=sha256(__file__),command=shlex.join([sys.executable,*sys.argv]),cases=[[8,1,.01],[32,1,.01],[8,2,.01],[8,1,0]],postprocessing='currentRGB + alpha*(generated[t]-generated[0]); alpha in [1,.5,.25]; diagnostic only, not silently replacing generated outputs',fresh_test_loaded=False)
    write_json(out/'plan.json',plan)
    engine=MotionEngine(inv);engine.scale=.01
    checkpoint=engine.register('motion',old/'training/checkpoint-1000.pt',1000,old)
    engine.warmup(samples[0]); rows=[]; equivalence=[]
    with (out/'rows.jsonl').open('x') as log:
        for si,sample in enumerate(samples):
            truth=sample['rgb'].numpy();arrays={'truth':truth}
            def record(mode,pred,**extra):
                score=score_prediction(engine.metric,pred,truth)
                row={**{k:sample[k] for k in ('sample_id','route','partition')},'mode':mode,**score,**extra}
                rows.append(row);arrays[mode]=pred;log.write(json.dumps(row)+'\n');log.flush()
                print(json.dumps(dict(window=si+1,total=len(samples),mode=mode,lpips=score['lpips'],ssim=score['ssim'])),flush=True)
            record('repeat_current',np.repeat(truth[:1],9,axis=0))
            engine.vae.dtype=torch.float32
            target=vae_decode(engine.vae,sample['target_latents'].cuda())
            record('oracle_vae_reconstruction',rgb8(target),uses_future_labels=True)
            repeated=torch.from_numpy(np.repeat(truth[:1],9,axis=0)).cuda().permute(3,0,1,2)[None].float()/127.5-1
            codec=vae_decode(engine.vae,vae_encode(engine.vae,repeated))
            record('repeat_through_vae',rgb8(codec))
            for steps,cfg,scale in plan['cases']:
                mode=f'generated_s{steps}_cfg{cfg}_scale{scale}'
                pred,latents,timing=generate(engine,sample,steps,cfg,scale)
                record(mode,pred,**timing)
                for alpha in (1.,.5,.25):
                    anchored=np.clip(truth[:1].astype(np.float32)+alpha*(pred.astype(np.float32)-pred[:1].astype(np.float32)),0,255).round().astype(np.uint8)
                    record(mode+f'_anchored{alpha}',anchored,postprocess_alpha=alpha)
                if steps==8 and cfg==1 and scale==.01:
                    torch.cuda.synchronize();start=time.perf_counter()
                    full=vae_decode(engine.vae,latents)
                    torch.cuda.synchronize();full_seconds=time.perf_counter()-start
                    full_rgb=rgb8(full);diff=int(np.abs(full_rgb.astype(np.int16)-pred.astype(np.int16)).max())
                    if diff!=0: raise ValueError(f'Full/stream uint8 decode mismatch {diff}')
                    engine.vae.dtype=torch.bfloat16
                    # Warm kernels once, then measure same latents without changing sampler.
                    vae_decode(engine.vae,latents)
                    torch.cuda.synchronize();start=time.perf_counter();bf16=vae_decode(engine.vae,latents)
                    torch.cuda.synchronize();bf16_seconds=time.perf_counter()-start
                    bf16_rgb=rgb8(bf16);record('same_latents_bf16_decode',bf16_rgb,decode_seconds=bf16_seconds)
                    equivalence.append(dict(sample_id=sample['sample_id'],full_stream_rgb_max_abs=diff,fp32_decode_seconds=full_seconds,bf16_decode_seconds=bf16_seconds,bf16_vs_fp32=score_prediction(engine.metric,bf16_rgb,full_rgb)))
                    engine.vae.dtype=torch.float32
                    torch.save(latents.float().cpu(),out/(sample['sample_id']+'-latents.pt'))
            np.savez_compressed(out/(sample['sample_id']+'-frames.npz'),**arrays)
            contact(out/(sample['sample_id']+'-contact.png'),{k:arrays[k] for k in ('truth','repeat_current','oracle_vae_reconstruction','generated_s8_cfg1_scale0.01','generated_s32_cfg1_scale0.01','generated_s8_cfg2_scale0.01','generated_s8_cfg1_scale0.01_anchored1.0')})
    modes=defaultdict(list)
    for row in rows:modes[row['mode']].append(row)
    summary={k:{metric:float(np.mean([r[metric] for r in values])) for metric in ('psnr_db','ssim','lpips')} for k,values in modes.items()}
    write_json(out/'results.json',dict(plan=plan,summary=summary,rows=rows,decode_equivalence=equivalence,environment=environment(),checkpoint=checkpoint,vae_sha256=sha256(VAE),metric=engine.metric_identity))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
