"""Export actual model outputs and an auditable, self-contained offline replay."""
import argparse
import base64
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import default_collate

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.navdp_intern_data import CAMERAS,digest,save_json
from scripts.navdp_depthpro2_model import NavDPDepthPro2
from scripts.reality_data import RealityPairs,move_batch,previous_warp
from scripts.reality_model import VisualGenerator
from scripts.reality_history import GeneratedHistory
from scripts.evaluate_reality import image_metrics,uint8_rgb


def png(array):
    output=io.BytesIO();Image.fromarray(array).save(output,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(output.getvalue()).decode()


def planner_input(data,ri,c,f,device):
    record=data.records[ri];path=Path(record['features'][CAMERAS[c]]['path'])
    cached=data.load(path);history=np.arange(f-7,f+1);valid=history>=0
    rgb=np.zeros((8,64,384),np.float32);rgb[valid]=cached[history[valid]]
    depth=np.asarray(Image.open(path.parent/'depth'/f'{f}.png'),np.float32)/1000
    depth[(depth<.1)|(depth>5)]=0
    return {'rgb':torch.tensor(rgb[None],device=device),'history_valid':torch.tensor(valid[None],device=device),
            'depth':torch.tensor(depth[None,None],device=device),'camera_index':torch.tensor([c],device=device)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--planner',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--steps',type=int,default=20)
    p.add_argument('--frames',type=int,default=24);p.add_argument('--episodes',type=int,default=2)
    args=p.parse_args();torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=False);config=state['config']
    data=RealityPairs(args.data,'val')
    if digest(args.data/'manifest.json')!=config['data_sha256']:raise ValueError('Data identity differs')
    model=VisualGenerator(config['kind'],config['width']).to(args.device).eval();model.load_state_dict(state['model'])
    nav_state=torch.load(args.planner,map_location='cpu',weights_only=False)
    if nav_state['data_identity']['encoder']!='Depth Pro 2-S':raise ValueError('Planner uses a different UVE')
    planner=NavDPDepthPro2(**nav_state['settings']['model']).to(args.device).eval();planner.load_state_dict(nav_state['model'])
    args.output.mkdir(parents=True,exist_ok=True)
    frames=[];raw_predictions=[];raw_truth=[];rows=[];branch_checks=[];causal_checks=[];temporal_errors=[];plan_errors=[]
    generator=torch.Generator(device=args.device).manual_seed(317)
    history_state=GeneratedHistory()
    selected=[];scenes=set()
    for ri,record in enumerate(data.records):
        if record['scene'] not in scenes:
            selected.append(ri);scenes.add(record['scene'])
        if len(selected)>=args.episodes:break
    if len(selected)<args.episodes:
        selected += [i for i in range(len(data.records)) if i not in selected][:args.episodes-len(selected)]
    with torch.no_grad():
        for ri in selected:
            record=data.records[ri];c=0;previous=None;previous_truth=None;last_frame=None
            items=[(i,f) for i,(r,cam,f) in enumerate(data.items) if r==ri and cam==c and f>0][:args.frames]
            for index,f in items:
                tick=time.perf_counter();raw=data[index];b=move_batch(default_collate([raw]),args.device)
                condition_ms=(time.perf_counter()-tick)*1000
                stream=(record['scene'],record['episode'],c,(c+1)%5)
                previous=history_state.get(stream,f,raw['recorded_timestamp'],bool(b['previous_valid'][0]))
                reset=previous is None
                history=mask=None
                if config['temporal'] and not reset:history,mask=previous_warp(previous,b,data.k)
                nav=planner_input(data,ri,c,f,args.device)
                if not torch.equal(nav['rgb'][0,-1],b['features'][0]):raise AssertionError('Branches do not share identical UVE tokens')
                nav_before=None
                if len(branch_checks)<2:
                    nav_before=planner.sample(nav,torch.Generator(device=args.device).manual_seed(817+f))
                rng_before=torch.get_rng_state().clone()
                if args.device=='cuda':torch.cuda.synchronize()
                tick=time.perf_counter()
                prediction=model.sample(b['features'],b['geometry'],b['view'],generator,args.steps,history,mask)
                if args.device=='cuda':torch.cuda.synchronize()
                sampling_ms=(time.perf_counter()-tick)*1000
                if not torch.equal(rng_before,torch.get_rng_state()):raise AssertionError('Visual sampling consumed global RNG')
                tick=time.perf_counter();trajectories,scores=planner.sample(nav,torch.Generator(device=args.device).manual_seed(817+f))
                if args.device=='cuda':torch.cuda.synchronize()
                planner_ms=(time.perf_counter()-tick)*1000
                if nav_before is not None:
                    unchanged=all(torch.equal(x,y) for x,y in zip(nav_before,(trajectories,scores)))
                    branch_checks.append({'token':raw['token'],'bitwise_equal':unchanged})
                    if not unchanged:raise AssertionError('Visualization changed planner output')
                if not causal_checks:
                    original=data.load
                    def changed_future(path):
                        array=np.array(original(path),copy=True)
                        if array.ndim and len(array)>f+1:array[f+1:]=0
                        return array
                    data.load=changed_future
                    changed=data.condition(ri,c,f);data.load=original
                    stable=all(np.array_equal(changed[key],raw[key].cpu().numpy()) for key in ['features','geometry','view'])
                    causal_checks.append({'token':raw['token'],'future_arrays_mutated_current_condition_identical':stable})
                    if not stable:raise AssertionError('Future changes affect current condition')
                pred=uint8_rgb(prediction[0].cpu().numpy().transpose(1,2,0));truth=uint8_rgb(raw['target'].numpy().transpose(1,2,0))
                visible=raw['visible'].numpy();metrics=image_metrics(pred,truth,visible);rows.append(metrics)
                raw_predictions.append(pred);raw_truth.append(truth)
                temporal_error=None
                if not reset:
                    warped_pred,temporal_mask=previous_warp(previous,b,data.k)
                    warped_truth,_=previous_warp(previous_truth,b,data.k)
                    support=temporal_mask.bool().expand_as(prediction)
                    if support.any():
                        residual=(prediction-warped_pred)-(b['target']-warped_truth)
                        temporal_error=float(residual.abs()[support].mean()/2);temporal_errors.append(temporal_error)
                chosen=int(scores[0].argmax());paths=trajectories[0].cpu().numpy();selected_path=paths[chosen]
                # Evaluation-only future labels are read strictly after model inference.
                pose_path=Path(record['features'][CAMERAS[c]]['path']).parent/'poses.npy'
                poses=data.load(pose_path);ade=fde=None
                if f+24<len(poses):
                    relative=np.linalg.inv(poses[f])@poses[f+1:f+25]
                    errors=np.linalg.norm(selected_path-relative[:,:2,3],axis=-1);ade=float(errors.mean());fde=float(errors[-1])
                    plan_errors.append([ade,fde])
                unknown=pred.copy();unknown[~visible]=(unknown[~visible].astype(float)*.3+np.array([195,73,175])*.7).astype(np.uint8)
                tick=time.perf_counter()
                images={key:png(value) for key,value in [('source',raw['source'].numpy()),('generated',pred),('truth',truth),
                    ('geometry',raw['geometry_rgb'].numpy()),('unknown',unknown)]}
                frame={'token':raw['token'],'scene':record['scene'],'episode':record['episode'],'recorded_step':f,
                    'nominal_timestamp':raw['recorded_timestamp'],'source_camera':CAMERAS[c],'target_camera':CAMERAS[1],
                    'history_reset':reset,'history':'self-generated' if not reset and config['temporal'] else 'none',
                    'selected_candidate':chosen,'candidate_scores':scores[0].cpu().tolist(),'candidate_xy_m':paths.tolist(),
                    'selected_xy_m':selected_path.tolist(),'PSNR_dB':metrics[1],'SSIM':metrics[2],
                    'observed_fraction':metrics[5],'aligned_temporal_residual_RGB_0_1':temporal_error,
                    'ADE_m':ade,'FDE_m':fde,'navigation':'unknown','cached_condition_ms':condition_ms,
                    'visual_sampling_ms':sampling_ms,'planner_ms':planner_ms,'PNG_encoding_ms':(time.perf_counter()-tick)*1000,
                    'images':images}
                frames.append(frame);previous=prediction;previous_truth=b['target'];last_frame=f
                history_state.put(stream,f,raw['recorded_timestamp'],prediction)
    if not frames:raise ValueError('No replay frames')
    np.save(args.output/'rollout-predictions.npy',np.stack(raw_predictions));np.save(args.output/'rollout-targets.npy',np.stack(raw_truth))
    summary={'visual_checkpoint':str(args.checkpoint),'visual_sha256':digest(args.checkpoint),'visual_step':state['global_step'],
        'planner_checkpoint':str(args.planner),'planner_sha256':digest(args.planner),'planner_step':nav_state['global_step'],
        'data_sha256':config['data_sha256'],'frames':len(frames),'device':args.device,'resolution_hw':[48,64],
        'temporal_model':config['temporal'],'rollout_PSNR_dB':float(np.mean(np.array(rows)[:,1])),
        'aligned_temporal_residual_RGB_0_1':float(np.mean(temporal_errors)) if temporal_errors else None,
        'temporal_contract':'Residual after source-depth camera-motion alignment; same valid mask. Dynamic objects untested.',
        'planner_ADE_m':float(np.mean(plan_errors,axis=0)[0]) if plan_errors else None,
        'planner_FDE_m':float(np.mean(plan_errors,axis=0)[1]) if plan_errors else None,'planner_labeled_frames':len(plan_errors),
        'branch_regression':branch_checks,'causal_checks':causal_checks,
        'unknown_regions':'purple; generated texture is not an observation','UVE':'shared identical frozen Depth Pro 2 cached tokens',
        'depth':'observed simulation depth; no new depth supervision','history_reset_count':sum(f['history_reset'] for f in frames),
        'input_rate':'nominal action-step timestamps only','generation_rate':'offline, see measured sampling time',
        'playback_rate':'user controlled; not a measured model update rate','latency_note':'cached UVE; no online encode, transfer or display queue',
        'not_full_data':not data.manifest['all_cached_scenes'],'navigation':'unknown',
        'scope':'paired simulated indoor camera views; not arbitrary aerial view or road deployment'}
    save_json(args.output/'summary.json',summary);save_json(args.output/'frames.json',frames)
    template=(ROOT/'scripts/reality_replay.html').read_text()
    payload=json.dumps({'summary':summary,'frames':frames},ensure_ascii=False).replace('</','<\\/')
    (args.output/'index.html').write_text(template.replace('__REPLAY_DATA__',payload))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
