"""Fixed four-development-window diagnostic; never opens sealed test payloads."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from miniworld_runtime import setup, sha256, ROOT
from prepare_miniworld_optimize_cache import inventory, load_sample, atomic_json
from evaluate_miniworld_lora_ablations import newdev_ids
from evaluate_miniworld_perceptual4_fast import read_fast_reference
from evaluate_miniworld_perceptual4_compiled import FAST_MODE
from evaluate_miniworld_motion import MotionEngine
from miniworld_lora import inject_attention_lora
from evaluate_miniworld_residual_perceptual_pilot import activate_candidate
from benchmark_miniworld_fast_residual import load_reference_inputs, COMPILE_SETTINGS
from evaluate_miniworld_deterministic_residual import generate_residual
from miniworld_fast_residual_decoder import generate_fast_residual
from miniworld_partitioned_residual_inference import generate_partitioned_residual
from miniworld_compiled_residual_forward import compiled_residual_forward
from benchmark_miniworld_decoder_precision import fresh_vae, CASES
from benchmark_miniworld_decoder_rms_compile import fused_rms_silu
from evaluate_miniworld_lora_speed import numerical_comparison
from evaluate_miniworld_lora import atomic_npz


@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    if args.out.exists():raise FileExistsError('Preserve diagnostic runs')
    args.out.mkdir(parents=True)
    base=ROOT/'runs/miniworld-optimize-20261207'
    inv=inventory(base,partitions={'dev'});ids=newdev_ids(inv,json.loads(Path(inv['manifest_path']).read_text()))
    ref=read_fast_reference(base/'residual-perceptual-pilot-evaluation-2304',inv,ids)
    selected=ref['plan']['preview_ids'];dev=json.loads((base/'perceptual4-compiled-dev32/results.json').read_text())
    lookup={r['sample_id']:r for r in dev['rows'] if r['mode']==FAST_MODE}
    atomic_json(args.out/'plan.json',{'code_sha256':sha256(Path(__file__)),'preview_ids':selected,
        'candidate':ref['candidate'],'test_payload_opened':False,'schedule':'4 original eager, then alternate old/new compiled calls on fixed4 dev, two repetitions each'})
    setup();engine=MotionEngine(inv);engine.vae.dtype=torch.float32
    cfg=ref['candidate']['lora_configuration'];lora=inject_attention_lora(engine.model,rank=cfg['rank'],alpha=cfg['alpha'])
    activate_candidate(engine,lora,ref['state'])
    inputs={};rows=[]
    def save(sid,arm,index,pred,latent,timing,expected):
        name=f'{sid}__{arm}_{index}.npz';atomic_npz(args.out/name,prediction=pred,latents=latent)
        row={'sample_id':sid,'arm':arm,'index':index,'timing':timing,'file':name,'sha256':sha256(args.out/name),
            **numerical_comparison(pred,latent,expected['prediction'],expected['latents'])}
        rows.append(row);atomic_json(args.out/'rows.json',rows)
        print(json.dumps({k:row[k] for k in ('sample_id','arm','index','rgb_exact','latent_exact','latent_max_abs')}),flush=True)
    for sid in selected:
        source,c,prior=load_reference_inputs(ref,load_sample(base,inv,sid));inputs[sid]=(source,c.cuda(),prior.cuda())
        pred,latent,timing=generate_residual(engine,*inputs[sid])
        with np.load(ref['directory']/ref['lookup'][sid]['raw_file'],allow_pickle=False) as e:
            save(sid,'eager',0,pred,latent,timing,e)
        if not rows[-1]['rgb_exact'] or not rows[-1]['latent_exact']:raise ValueError('Eager reference failed')
    from miniworld.vae.wan22_vae import Wan2_2_VAE
    decoder,info=fresh_vae(Wan2_2_VAE,CASES[2],'cuda')
    with torch._dynamo.config.patch(**COMPILE_SETTINGS),fused_rms_silu(decoder.model) as fusion,compiled_residual_forward(engine.model.net) as compiled:
        for sid in selected:
            with np.load(base/'perceptual4-compiled-dev32'/lookup[sid]['raw_file'],allow_pickle=False) as e:
                for index in range(2):
                    for arm in ('original','partitioned'):
                        if arm=='original':pred,latent,timing=generate_fast_residual(engine,*inputs[sid],decoder_vae=decoder)
                        else:pred,latent,timing=generate_partitioned_residual(engine,*inputs[sid],decoder_vae=decoder,partition='dev',allowed_ids=set(selected))
                        save(sid,arm,index,pred,latent,timing,e)
    atomic_json(args.out/'runtime.json',{'compiled':compiled,'fusion':fusion,'decoder':info})
    atomic_json(args.out/'results.json',{'status':'complete','rows':rows,'test_payload_opened':False})


if __name__=='__main__':main()
