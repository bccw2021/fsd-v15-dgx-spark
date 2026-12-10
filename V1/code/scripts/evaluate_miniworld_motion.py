"""Dev-only motion-scale/checkpoint selection and one frozen held-out evaluation."""
from __future__ import annotations
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import sys
import time
import numpy as np
from PIL import Image, ImageDraw
import torch
from miniworld_runtime import ROOT, BASE, VAE, environment, setup, sha256, write_json
from miniworld_motion_condition import condition_for_motion, causal_current_speed
from miniworld_experiment_condition import deterministic_donors, validate_donor
from evaluate_miniworld_expanded import EvaluationEngine, score_prediction, sample_seed, tensor_digest
from run_miniworld_single import save_video
from run_miniworld_motion import OLD, SCALES, MODES, SOURCES, inventory, load_samples, progress


def equal_route(rows):
    if not rows or any(r['partition']!='dev' or not np.isfinite(r['lpips']) for r in rows):
        raise ValueError('Selection is dev-only with finite LPIPS')
    if len({r['sample_id'] for r in rows}) != len(rows):raise ValueError('Duplicate dev sample')
    routes=defaultdict(list)
    for r in rows:routes[r['route']].append(r['lpips'])
    means={k:float(np.mean(v)) for k,v in sorted(routes.items())}
    return float(np.mean(list(means.values()))),means


def mode_spec(mode,scale):
    specs={'static_base':('base',0.,'none'),'motion_base':('base',scale,'none'),
      'static_uve':('static',0.,'correct'),'motion_uve':('motion',scale,'correct'),
      'static_uve_motion_pose':('static',scale,'correct'),
      'motion_uve_static_pose':('motion',0.,'correct'),
      'motion_uve_wrong_speed':('motion',scale,'correct')}
    if mode not in specs:raise ValueError('Unknown generated mode')
    return specs[mode]


def validate_frozen_scale(run,inv):
    value=json.loads((run/'scale-selection.json').read_text())
    prov=value['provenance']
    if prov['manifest_sha256']!=inv['manifest_sha256'] or prov['cache_index_sha256']!=inv['cache_index_sha256'] or prov['experiment_plan_sha256']!=sha256(run/'experiment-plan.json'):
        raise ValueError('Scale selection plan/data changed')
    for name,digest in prov['source_sha256'].items():
        if sha256(ROOT/name)!=digest:raise ValueError(f'Scale selection code changed: {name}')
    if tuple(c['scale'] for c in value['candidates'])!=SCALES:raise ValueError('Scale candidate coverage changed')
    expected={sid for sid,row in inv['data_rows'].items() if row['eval_partition']=='dev'}
    for c in value['candidates']:
        if {r['sample_id'] for r in c['rows']}!=expected:raise ValueError('Scale selection dev coverage mismatch')
        mean,_=equal_route(c['rows'])
        if abs(mean-c['dev_route_equal_lpips'])>1e-12:raise ValueError('Scale selection score mismatch')
    chosen=min(value['candidates'][1:],key=lambda r:(r['dev_route_equal_lpips'],r['scale']))
    if value['selected_units_per_meter']!=chosen['scale']:raise ValueError('Frozen scale violates selection rule')
    return value


def wrong_speed_sample(sample,donor):
    validate_donor(sample,donor)
    original,other=causal_current_speed(sample),causal_current_speed(donor)
    source=dict(sample)
    source['history_speed_mps']=torch.full_like(torch.as_tensor(sample['history_speed_mps']),other['speed_mps'])
    metadata=dict(donor_sample_id=donor['sample_id'],donor_route=donor['route'],donor_recording_day=donor['recording_day'],donor_observed_speed_mps=other['speed_mps'],donor_speed_timestamp_s=other['speed_timestamp_s'],recipient_observed_speed_mps=original['speed_mps'],speed_difference_mps=other['speed_mps']-original['speed_mps'],speed_source='synthetic wrong-speed ablation; donor value substituted into recipient timeline only for controlled conditioning; timestamps do not describe a real receiver speed measurement',speed_policy='synthetic donor speed held constant; recipient image/CAN timestamps retained only to validate unchanged observation availability')
    return source,metadata


class MotionEngine(EvaluationEngine):
    def __init__(self,inv):
        super().__init__(inv,17,8)
        self.states={}
        self.active=None
        self.scale=0.

    def register(self,name,path,step,run):
        state=torch.load(path,map_location='cpu',weights_only=True)
        if state['step']!=step or state['config']['base_sha256']!=self.base_hash:
            raise ValueError('Checkpoint step/base mismatch')
        mp=run/('data-complete/manifest.json' if name=='static' else 'data/manifest.json')
        if state['config']['manifest_sha256']!=sha256(mp) or state['config']['cache_index_sha256']!=sha256(run/'cache/index.json'):
            raise ValueError('Checkpoint original run data mismatch')
        if state['config']['plan_sha256']!=sha256(run/'experiment-plan.json'):
            raise ValueError('Checkpoint original experiment plan changed')
        for n,digest in state['config']['code_sha256'].items():
            if sha256(ROOT/n)!=digest:raise ValueError(f'Checkpoint code changed: {n}')
        if name=='motion' and (state['config']['scale_selection_sha256']!=sha256(run/'scale-selection.json') or state['config']['units_per_meter']!=self.scale):
            raise ValueError('Motion checkpoint/scale mismatch')
        self.states[name]={k:v.clone() for k,v in state['adapter'].items()}
        self.active=None
        return dict(path=str(path),sha256=sha256(path),step=step)

    def activate(self,name):
        if name=='base':return
        if name!=self.active:
            self.adapter.load_state_dict(self.states[name],strict=True)
            self.model.eval();self.active=name

    @torch.inference_mode()
    def generate(self,sample,mode,donor=None,steps=None):
        from miniworld_sequential import sample_sequential
        from miniworld.vae.codec import StreamingVAEDecoder
        adapter,scale,features=mode_spec(mode,self.scale);self.activate(adapter)
        seed=sample['initial_latent'].to('cuda')
        source=sample
        synthetic=None
        if mode=='motion_uve_wrong_speed':
            if donor is None:raise ValueError('Wrong-speed arm requires donor')
            source,synthetic=wrong_speed_sample(sample,donor)
        torch.cuda.synchronize();start=time.perf_counter()
        condition,meta=condition_for_motion(source,rollout_frames=3,units_per_meter=scale,feature_mode=features)
        if synthetic:meta.update(synthetic)
        torch.cuda.synchronize();condition_seconds=time.perf_counter()-start
        noise_seed=sample_seed(sample['sample_id'],17)
        noise=torch.randn((1,48,3,16,28),generator=torch.Generator(device='cuda').manual_seed(noise_seed),device='cuda')
        noise_hash,cond_hash=tensor_digest(noise),tensor_digest(condition)
        decoder=StreamingVAEDecoder(self.vae);decoded=[];decode_seconds=[]
        def on_chunk(latent,record):
            torch.cuda.synchronize();started=time.perf_counter();decoded.append(decoder.step(latent));torch.cuda.synchronize();decode_seconds.append(time.perf_counter()-started)
        decoder.begin();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
        try:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                result=sample_sequential(self.model.net,seed,condition,steps=steps or 8,noise=noise,timestep_shift=self.model.timestep_shift,cfg_scale=1.,on_chunk=on_chunk)
        finally:decoder.end()
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        rgb=torch.cat(decoded,dim=2)[0].permute(1,2,3,0).clamp(-1,1)
        pred=((rgb+1)*127.5).round().byte().cpu().numpy()
        if pred.shape!=(9,256,448,3) or not torch.isfinite(result.latents).all():raise ValueError('Invalid generation')
        return pred,result.latents.detach().float().cpu(),dict(generation_seconds=elapsed,condition_seconds=condition_seconds,decode_chunk_seconds=decode_seconds,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),noise_seed=noise_seed,noise_sha256=noise_hash,condition_sha256=cond_hash,condition_metadata=meta,sampler=result.metadata)

    def warmup(self,sample):
        if not self.warmed:
            start=time.perf_counter();self.generate(sample,'static_base',steps=1);self.warmup_seconds=time.perf_counter()-start;self.warmed=True


def row_for(engine,sample,mode,pred,timing):
    started=time.perf_counter()
    score=score_prediction(engine.metric,pred,sample['rgb'].numpy())
    return {**{k:sample[k] for k in ('sample_id','route','split','partition','recording_day')},'mode':mode,**score,**timing,'cpu_metric_seconds':time.perf_counter()-started}


def provenance(args,inv,engine):
    return dict(command=shlex.join([sys.executable,*sys.argv]),created_utc=datetime.now(timezone.utc).isoformat(),environment=environment(),manifest_sha256=inv['manifest_sha256'],cache_index_sha256=inv['cache_index_sha256'],experiment_plan_sha256=sha256(args.run/'experiment-plan.json'),source_sha256={n:sha256(ROOT/n) for n in SOURCES},base_sha256=engine.base_hash,vae_sha256=sha256(VAE),metric=engine.metric_identity,metric_sanity=engine.metric_sanity,model=engine.model_info,warmup_seconds=engine.warmup_seconds,sampling_steps=8,seed=17,timing_scope='synchronized sampler plus causal VAE decode; excludes UVE, seed encoding, condition building, CPU metrics, I/O; shared GPU',evaluation_contract=dict(observed_frame_excluded=True,paired_noise=True,recording_day_disjoint=True,test_not_used_for_selection=True))


def scale_stage(args,inv,samples,engine):
    target=args.run/'scale-selection.json'
    if target.exists():raise FileExistsError('Scale already frozen')
    candidates=[]
    engine.warmup(samples[0])
    for scale in SCALES:
        engine.scale=scale;rows=[]
        for i,sample in enumerate(samples):
            pred,_,timing=engine.generate(sample,'motion_base');rows.append(row_for(engine,sample,'motion_base',pred,timing))
            progress(args.run,'scale_dev',scale=scale,completed=i+1,total=len(samples))
        mean,routes=equal_route(rows)
        candidates.append(dict(scale=scale,units_per_meter=scale,dev_route_equal_lpips=mean,dev_route_lpips=routes,rows=rows))
        print(json.dumps(dict(scale=scale,dev_lpips=mean)),flush=True)
    positive=min(candidates[1:],key=lambda r:(r['dev_route_equal_lpips'],r['scale']))
    static=candidates[0]
    best=min(candidates,key=lambda r:(r['dev_route_equal_lpips'],r['scale']))
    write_json(target,dict(selected_scale=positive['scale'],selected_units_per_meter=positive['scale'],overall_best_scale=best['scale'],static_is_better=static['dev_route_equal_lpips']<positive['dev_route_equal_lpips'],positive_beats_static=positive['dev_route_equal_lpips']<static['dev_route_equal_lpips'],candidates=candidates,selection_policy='Minimum dev equal-route LPIPS among predeclared positive candidates; zero separately diagnosed',manifest_sha256=inv['manifest_sha256'],cache_index_sha256=inv['cache_index_sha256'],provenance=provenance(args,inv,engine)))
    progress(args.run,'scale_frozen',selected_scale=positive['scale'],overall_best_scale=best['scale'])


def select_stage(args,inv,samples,engine):
    target=args.run/'selection.json'
    if target.exists():raise FileExistsError('Checkpoint already frozen')
    scale=validate_frozen_scale(args.run,inv);engine.scale=scale['selected_units_per_meter'];engine.warmup(samples[0]);candidates=[]
    for step in (250,500,1000):
        info=engine.register('motion',args.run/f'training/checkpoint-{step}.pt',step,args.run);rows=[]
        for i,sample in enumerate(samples):
            pred,_,timing=engine.generate(sample,'motion_uve');rows.append(row_for(engine,sample,'motion_uve',pred,timing))
            progress(args.run,'checkpoint_dev',checkpoint_step=step,completed=i+1,total=len(samples))
        mean,routes=equal_route(rows);candidates.append(dict(**info,dev_route_equal_lpips=mean,dev_route_lpips=routes,rows=rows))
        print(json.dumps(dict(step=step,dev_lpips=mean)),flush=True)
    chosen=min(candidates,key=lambda r:(r['dev_route_equal_lpips'],r['step']))
    write_json(target,dict(selected_step=chosen['step'],selected_checkpoint={k:chosen[k] for k in ('path','sha256','step')},candidates=candidates,scale_selection_sha256=sha256(args.run/'scale-selection.json'),provenance=provenance(args,inv,engine)))
    progress(args.run,'checkpoint_frozen',selected_step=chosen['step'])


def contact(path,arrays):
    columns=[0,2,4,6,8];thumb=(224,128);label=150;row_h=154
    canvas=Image.new('RGB',(label+len(columns)*thumb[0],len(arrays)*row_h),'#111827');draw=ImageDraw.Draw(canvas)
    for i,(name,frames) in enumerate(arrays.items()):
        draw.text((8,i*row_h+20),name,fill='white')
        for j,t in enumerate(columns):
            canvas.paste(Image.fromarray(frames[t]).resize(thumb),(label+j*thumb[0],i*row_h+22))
            draw.text((label+j*thumb[0]+4,i*row_h+4),f'+{t/10:.1f}s',fill='white')
    canvas.save(path)


def test_stage(args,inv,samples,engine):
    out=args.run/'evaluation';out.mkdir(exist_ok=True)
    if (out/'metrics.json').exists() or list(out.glob('*-frames.npz')):raise FileExistsError('Test run already started; preserve once-only evaluation')
    scale=validate_frozen_scale(args.run,inv);selection=json.loads((args.run/'selection.json').read_text())
    if selection['scale_selection_sha256']!=sha256(args.run/'scale-selection.json'):raise ValueError('Frozen scale changed')
    for frozen in (scale,selection):
        prov=frozen['provenance']
        if prov['manifest_sha256']!=inv['manifest_sha256'] or prov['cache_index_sha256']!=inv['cache_index_sha256'] or prov['experiment_plan_sha256']!=sha256(args.run/'experiment-plan.json'):raise ValueError('Frozen selection plan/data changed')
        for name,digest in prov['source_sha256'].items():
            if sha256(ROOT/name)!=digest:raise ValueError('Selection code changed before test')
    engine.scale=scale['selected_units_per_meter']
    oldselection=json.loads((OLD/'selection.json').read_text())
    chosen=selection['selected_checkpoint'];static_path=OLD/'training/checkpoint-1000.pt'
    static=engine.register('static',static_path,1000,OLD)
    oldchosen=oldselection['selected_checkpoint']
    if oldchosen['step']!=1000 or oldchosen['sha256']!=static['sha256']:
        raise ValueError('Static adapter differs from prior frozen dev selection')
    plan=json.loads((args.run/'experiment-plan.json').read_text())
    if static['sha256']!=plan['old_static_checkpoint']['sha256']:raise ValueError('Static checkpoint changed')
    motion_path=args.run/f"training/checkpoint-{chosen['step']}.pt"
    if sha256(motion_path)!=chosen['sha256']:raise ValueError('Selected checkpoint changed')
    motion=engine.register('motion',motion_path,chosen['step'],args.run)
    # Warmup uses dev only; test tensors never affect any choice or timing warmup.
    warm=load_samples(args.run,inv,{'dev'})[0];engine.warmup(warm)
    donor_ids=deterministic_donors(samples,17);by_id={s['sample_id']:s for s in samples};rows=[]
    metadata={k:dict(sample_id=v['sample_id'],route=v['route'],partition=v['partition'],recording_day=v['recording_day']) for k,v in by_id.items()}
    write_json(out/'frozen-test-contract.json',dict(scale_selection_sha256=sha256(args.run/'scale-selection.json'),checkpoint_selection_sha256=sha256(args.run/'selection.json'),expected_samples=list(metadata.values()),donor_ids=donor_ids,modes=list(MODES),provenance=provenance(args,inv,engine)))
    with (out/'rows.jsonl').open('x') as log:
        for i,sample in enumerate(samples):
            arrays={'truth':sample['rgb'].numpy()};window_rows=[]
            modes=list(MODES[i%len(MODES):]+MODES[:i%len(MODES)])
            for mode in modes:
                if mode=='repeat_current':
                    pred=np.repeat(sample['rgb'][:1].numpy(),9,axis=0);timing=dict(generation_seconds=0.)
                else:
                    pred,_,timing=engine.generate(sample,mode,by_id[donor_ids[sample['sample_id']]] if mode=='motion_uve_wrong_speed' else None)
                row=row_for(engine,sample,mode,pred,timing);window_rows.append(row);rows.append(row);arrays[mode]=pred;log.write(json.dumps(row)+'\n');log.flush()
                progress(args.run,'test',completed_windows=i,window=i+1,total_windows=len(samples),mode=mode,sample_id=sample['sample_id'])
            noise={r['noise_sha256'] for r in window_rows if r['mode']!='repeat_current'}
            if len(noise)!=1:raise ValueError('Noise not paired across arms')
            np.savez_compressed(out/f"{sample['sample_id']}-frames.npz",**arrays)
            if i==0:
                ordered={'truth':arrays['truth'],**{m:arrays[m] for m in MODES}}
                contact(out/f"{sample['sample_id']}-contact.png",ordered)
                for mode,frames in ordered.items():save_video(out/f"{sample['sample_id']}-{mode}.mp4",torch.from_numpy(frames))
    write_json(out/'metrics.json',dict(rows=rows,expected_samples=list(metadata.values()),provenance=provenance(args,inv,engine),scale_selection=scale,checkpoint_selection=selection,static_checkpoint=static,motion_checkpoint=motion,donor_ids=donor_ids))
    progress(args.run,'evaluation_complete',windows=len(samples),rows=len(rows))


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('stage',choices=('scale','select','test'));p.add_argument('--run',type=Path,default=ROOT/'runs/miniworld-motion-20261207');args=p.parse_args();setup()
    inv=inventory(args.run);samples=load_samples(args.run,inv,{'test'} if args.stage=='test' else {'dev'})
    if not samples or any(s['partition']!=('test' if args.stage=='test' else 'dev') for s in samples):raise ValueError('Wrong evaluation partition')
    engine=MotionEngine(inv)
    {'scale':scale_stage,'select':select_stage,'test':test_stage}[args.stage](args,inv,samples,engine)
if __name__=='__main__':main()
