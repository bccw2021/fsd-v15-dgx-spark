"""Independent CPU scorer: saved RGB and delayed arrivals only; never imports a model."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shlex
import signal
import sys
import time
import numpy as np
from miniworld_verified_io import ROOT, RUN, POLICY, digest, save_npz, save_png, write_json
from miniworld_online_ground_truth import trajectory_reference, score_trajectories


def read(path,default=None):
    p=Path(path)
    return json.loads(p.read_text()) if p.exists() else default


def validate_prediction(p):
    anchor=p['source_timestamp_s']
    if not np.isfinite(anchor):raise ValueError('Nonfinite prediction anchor')
    for stamps in (p['input_history_timestamps_s'],p['input_can_timestamps_s'],
                   p['driver']['history_timestamp_s'],p['driver']['speed_timestamp_s']):
        a=np.asarray(stamps,dtype=np.float64)
        if a.shape!=(4,) or not np.isfinite(a).all() or (a>anchor+1e-8).any():
            raise ValueError('Future or invalid observation in immutable prediction')
    for history,can in ((p['input_history_timestamps_s'],p['input_can_timestamps_s']),
                        (p['driver']['history_timestamp_s'],p['driver']['speed_timestamp_s'])):
        times=np.asarray(history);ages=times-np.asarray(can)
        if abs(times[-1]-anchor)>1e-8 or (np.diff(times)<=0).any() or (ages<0).any() or (ages>.100001).any():
            raise ValueError('CAN is future/stale for its history frame, or history anchor mismatches')
    if p['history_frame_indices']!=[p['frame_index']-i for i in (6,4,2,0)]:
        raise ValueError('Video raw history frame mismatch')
    if p['driver_history_frame_indices']!=[p['frame_index']-i for i in (30,20,10,0)]:
        raise ValueError('Driver raw history frame mismatch')
    if p['id']!=f'e{p["epoch"]:05d}-s{p["sequence"]:06d}':
        raise ValueError('Prediction ID mismatch')


def target_arrivals(run,p,offsets):
    """Exact original frame IDs within one replay epoch; never nearest-neighbor."""
    ep=read(run/'epochs'/f'e{p["epoch"]:05d}.json',{})
    rows=[]
    for dt in offsets:
        idx=p['frame_index']+round(dt*20)
        arrival=read(run/'arrivals'/f'e{p["epoch"]:05d}'/f'{idx:06d}.json')
        if arrival is None:
            # A frame already passed in the source is a gap, not a future wait.
            missing=ep.get('state')=='closed' or ep.get('reached_frame_index',-1)>=idx
            return ('missing' if missing else 'waiting'),[],f'原始帧 {idx} '+('缺失或片段已结束' if missing else '尚未到达')
        if any(arrival[k]!=p[k] for k in ('epoch','clip','route')) or arrival['frame_index']!=idx:
            raise ValueError('Arrival identity mismatch')
        if not all(np.isfinite(arrival[k]) for k in ('timestamp_s','captured_monotonic','source_due_monotonic',
                'captured_at_unix','source_due_at_unix','pause_total_seconds')):
            raise ValueError('Nonfinite arrival clock')
        error=arrival['timestamp_s']-p['source_timestamp_s']-dt
        if abs(error)>POLICY['alignment_tolerance_s']+1e-7:
            raise ValueError('Target timestamp exceeds fixed 25 ms tolerance')
        if arrival['captured_monotonic']+1e-6<arrival['source_due_monotonic']:
            raise ValueError('Target made available before replay clock deadline')
        rows.append(arrival)
    return 'paired',rows,'原始帧号和时间戳已配对'


def latency(p,publication,arrival,offset):
    # Video boot clock maps to host clock at first source frame; pauses shift it.
    paused=abs(arrival['pause_total_seconds']-p['anchor_clock']['pause_total_seconds'])>1e-6
    raw=(publication['published_at_unix']-arrival['source_due_at_unix'])*1000
    return {'publish_lateness_ms':max(0.,raw),'publish_margin_ms':-raw,
            'publication_late':raw>0,'timeliness_eligible':not paused,
            'pause_changed_during_horizon':paused,'nominal_horizon_s':offset}


def mean_metrics(rows):
    return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]} if rows else {}


class Scorer:
    def __init__(self,run):
        import torch
        from measure_miniworld_perceptual import load_metric,metric_sanity
        self.run=Path(run);torch.set_num_threads(2)
        self.metric,identity=load_metric(ROOT/'.deps/miniworld')
        write_json(self.run/'scorer-launch.json',{'created_utc':datetime.now(timezone.utc).isoformat(),
            'command':shlex.join([sys.executable,*sys.argv]),'pid':__import__('os').getpid(),
            'device':'CPU','threads':2,'python':platform.python_version(),
            'versions':{x:version(x) for x in ('numpy','scipy','torch','pillow','lpips','torchvision')},
            'source_sha256':{str(Path(__file__).relative_to(ROOT)):digest(__file__),
                'scripts/measure_miniworld_perceptual.py':digest(ROOT/'scripts/measure_miniworld_perceptual.py'),
                'scripts/miniworld_online_ground_truth.py':digest(ROOT/'scripts/miniworld_online_ground_truth.py')},
            'evaluation_plan_sha256':digest(self.run/'evaluation-plan.json'),
            'metric':identity,'metric_sanity':metric_sanity(self.metric),
            'independence':'Separate CPU process; no access to inference conditions; labels gated by same-epoch arrivals',
            'crop':'Source center crop [1,105,1163,769] from 1164x874; PIL bilinear resize to448x256; same source API for RGB input/reference',
            'rgb':'Lossless uint8 RGB before display JPEG; float32 /255; LPIPS normalize=True',
            'ssim':'Gaussian11 sigma1.5 population covariance, valid centers, RGB average; range1',
            'psnr':'-10log10(mean squared RGB error); float64 accumulation; max120dB',
            'frames':'Only future frame1..8; observed/reconstructed frame0 excluded'})

    def video(self,p,arrivals,publication):
        from measure_miniworld_perceptual import ssim_rgb,lpips_frames
        if digest(self.run/p['raw_file'])!=p['raw_sha256']:raise ValueError('Prediction lossless hash changed')
        with np.load(self.run/p['raw_file'],allow_pickle=False) as z:
            prediction=z['prediction'].copy();anchor=z['anchor_rgb'].copy()
        if prediction.dtype!=np.uint8 or prediction.shape!=(9,256,448,3):raise ValueError('Bad saved video')
        truth=[]
        for row in arrivals:
            file=self.run/row['rgb_file']
            if digest(file)!=row['rgb_sha256']:raise ValueError('Observed RGB hash changed')
            truth.append(np.load(file,allow_pickle=False))
        truth=np.stack(truth);baseline=np.repeat(anchor[None],8,axis=0)
        target=truth.astype(np.float32)/255.
        methods={'model':prediction[1:],'repeat_current':baseline}
        values={}
        for name,a in methods.items():
            x=a.astype(np.float32)/255.
            perceptual=lpips_frames(self.metric,x,target,4)
            values[name]=[{'ssim':ssim_rgb(u,v),'lpips':lp,
                'psnr_db':float(-10*np.log10(max(float(np.mean((u.astype(np.float64)-v.astype(np.float64))**2)),1e-12)))}
                for u,v,lp in zip(x,target,perceptual)]
        out=self.run/'public'/('eval-'+p['id'])
        frames=[]
        for j,row in enumerate(arrivals):
            files={}
            for kind,a in [('prediction',prediction[j+1]),('truth',truth[j]),('baseline',baseline[j])]:
                file=out/f'{kind}-{j+1:02d}.png';save_png(file,a);files[kind+'_image']=str(file.relative_to(self.run/'public'))
            # Fixed scale, no independent stretching per frame. Error0 black, 64+ red/yellow.
            error=np.abs(prediction[j+1].astype(np.float64)-truth[j].astype(np.float64)).mean(-1)
            scale=np.clip(error/64.,0,1)
            heat=np.stack([255*scale,255*np.maximum(0,(scale-.5)*2),np.zeros_like(scale)],axis=-1)
            file=out/f'error-{j+1:02d}.png';save_png(file,heat)
            prev_pred=anchor if j==0 else prediction[j]
            prev_truth=anchor if j==0 else truth[j-1]
            change_error=float(np.abs((prediction[j+1].astype(np.float64)-prev_pred)-(truth[j].astype(np.float64)-prev_truth)).mean())
            frames.append({'horizon_s':(j+1)/10,'frame_index':row['frame_index'],
                'target_timestamp_s':row['timestamp_s'],'actual_offset_s':row['timestamp_s']-p['source_timestamp_s'],
            'alignment_error_ms':1000*(row['timestamp_s']-p['source_timestamp_s']-(j+1)/10),
                'target_host_due_unix':row['source_due_at_unix'],
                **files,'error_image':str(file.relative_to(self.run/'public')),
                'metrics':{k:values[k][j] for k in methods},'temporal_change_error_rgb255':change_error,
                **latency(p,publication,row,(j+1)/10)})
        reference=self.run/'references'/(p['id']+'.npz')
        save_npz(reference,truth=truth,repeat_current=baseline)
        model=mean_metrics(values['model']);base=mean_metrics(values['repeat_current'])
        return {'frames':frames,'video':{'model':model,'repeat_current':base,
            'delta':{k:model[k]-base[k] for k in model},
            'temporal_change_error_rgb255':float(np.mean([f['temporal_change_error_rgb255'] for f in frames])),
            'motion_note':'帧间 RGB 变化误差仅作诊断，不能证明位移正确。车辆区域无独立标注，定量分数未测。',
            'error_map_scale':'RGB各通道绝对误差均值，0..64灰度级固定色标；64以上饱和',
            'reference_file':str(reference.relative_to(self.run)),'reference_sha256':digest(reference),
            'arrival_files':[f'arrivals/e{p["epoch"]:05d}/{r["frame_index"]:06d}.json' for r in arrivals]}}

    def update(self,p):
        validate_prediction(p)
        file=self.run/'evaluations'/(p['id']+'.json')
        result=read(file)
        if result and result['video_status']!='waiting' and result['trajectory_status']!='waiting':return result
        publication=read(self.run/'publication'/(p['id']+'.json'))
        if publication is None:return None
        start=time.perf_counter()
        if result is None:
            result={k:p[k] for k in ('id','sequence','epoch','clip','route','feature_trace')}
            result.update(anchor_frame_index=p['frame_index'],anchor_timestamp_s=p['source_timestamp_s'],
                anchor_elapsed_s=p['source_elapsed_s'],status='waiting',video_status='waiting',trajectory_status='waiting',
                timing={**p['timing'],'cutoff_to_publish_ms':1000*publication['cutoff_to_publish_seconds'],
                    'json_publication_seconds':publication['json_publication_seconds'],'scoring_seconds':0.},
                provenance={'prediction_file':'predictions/'+p['id']+'.json','prediction_json_sha256':digest(self.run/'predictions'/(p['id']+'.json')),
                    'prediction_rgb_sha256':p['raw_sha256'],'evaluation_plan_sha256':p['evaluation_plan_sha256'],
                    'reference':'comma2k19 same native frame and replay epoch; no generated reference',
                    'independence':'Existing development clips exposed to driver training and video model selection; not joint held-out test'})
        messages=[]
        if result['video_status']=='waiting':
            state,arrivals,message=target_arrivals(self.run,p,POLICY['video_offsets_s'])
            if state=='paired':result.update(self.video(p,arrivals,publication))
            result['video_status']=state;messages.append('画面：'+message)
        if result['trajectory_status']=='waiting':
            state,arrivals,message=target_arrivals(self.run,p,POLICY['driver_offsets_s'])
            if state=='paired':
                reference=trajectory_reference(p['source_directory'],p['frame_index'],arrivals[-1]['frame_index'])
                score=score_trajectories(p['driver'],reference,p['speed_mps'])
                result['trajectory']={**score,'top1_xy_m':p['driver']['trajectories'][p['driver']['selected']],
                    'reference_xy_m':reference['target_xy_m'],'baseline_xy_m':score['CAN_CV_target_xy_m'],
                    'top1_ade_m':score['top1_ADE_m'],'top1_fde_m':score['top1_FDE_m'],
                    'baseline_ade_m':score['CAN_CV_ADE_m'],'baseline_fde_m':score['CAN_CV_FDE_m'],
                    'reference_note':reference['reference_kind'],'reference':reference,
                    'timeliness':[{**latency(p,publication,row,dt),'target_host_due_unix':row['source_due_at_unix']} for row,dt in zip(arrivals,POLICY['driver_offsets_s'])]}
            result['trajectory_status']=state;messages.append('轨迹：'+message)
        states=[result['video_status'],result['trajectory_status']]
        result['status']='waiting' if 'waiting' in states else ('missing' if 'missing' in states else 'paired')
        result['prediction_expired']=publication['cutoff_to_publish_seconds']>.1
        result['message']=('预测已过期，正在事后核验。' if result['prediction_expired'] else '')+'；'.join(messages)
        result['timing']['scoring_seconds']+=time.perf_counter()-start
        result['updated_at_unix']=time.time()
        write_json(file,result)
        return result


def distribution(xs):
    return {'median':float(np.median(xs)),'p95':float(np.percentile(xs,95)),'n':len(xs)} if xs else {'median':None,'p95':None,'n':0}


def summarize(run,predictions,records):
    seen=set();unique=[]
    for record in sorted(records,key=lambda r:r['sequence']):
        key=(record['route'],record['anchor_frame_index'])
        if key in seen:continue
        seen.add(key);unique.append(record)
    aggregate_duplicate_records=len(records)-len(unique)
    records=unique
    v=[r for r in records if r.get('video_status')=='paired'];t=[r for r in records if r.get('trajectory_status')=='paired']
    routes=sorted({p['route'] for p in predictions})
    # Each route gets equal weight; windows within each route get equal weight.
    def route_mean(rows,fn):
        values=[float(np.mean([fn(r) for r in rows if r['route']==route])) for route in routes if any(r['route']==route for r in rows)]
        return float(np.mean(values)) if values else None
    metrics=('ssim','lpips','psnr_db')
    video={name:{m:route_mean(v,lambda r,n=name,k=m:r['video'][n][k]) for m in metrics} for name in ('model','repeat_current')}
    video['per_horizon']=[{'horizon_s':(j+1)/10,**{n:{m:route_mean(v,lambda r,n=n,m=m,j=j:r['frames'][j]['metrics'][n][m]) for m in metrics} for n in ('model','repeat_current')}} for j in range(8)]
    trajectory={k:route_mean(t,lambda r,k=k:r['trajectory'][k]) for k in ('top1_ade_m','top1_fde_m','baseline_ade_m','baseline_fde_m')}
    trajectory['per_horizon']=[{'horizon_s':dt,
        'top1_error_m':route_mean(t,lambda r,j=j:r['trajectory']['top1_per_horizon_error_m'][j]),
        'baseline_error_m':route_mean(t,lambda r,j=j:float(np.linalg.norm(np.asarray(r['trajectory']['baseline_xy_m'])[j]-np.asarray(r['trajectory']['reference_xy_m'])[j])))}
        for j,dt in enumerate(POLICY['driver_offsets_s'])]
    route_rows=[]
    for route in routes:
        vr=[r for r in v if r['route']==route];tr=[r for r in t if r['route']==route]
        route_rows.append({'route':route,'clip':next(p['clip'] for p in predictions if p['route']==route),
            'unique_windows':len(vr),'trajectory_windows':len(tr),
            'model_lpips':route_mean(vr,lambda r:r['video']['model']['lpips']),
            'baseline_lpips':route_mean(vr,lambda r:r['video']['repeat_current']['lpips']),
            'top1_ade_m':route_mean(tr,lambda r:r['trajectory']['top1_ade_m']),
            'baseline_ade_m':route_mean(tr,lambda r:r['trajectory']['baseline_ade_m']),
            'lpips_delta_range':[min((r['video']['delta']['lpips'] for r in vr),default=None),max((r['video']['delta']['lpips'] for r in vr),default=None)],
            'window_lpips_model_sd':float(np.std([r['video']['model']['lpips'] for r in vr])) if vr else None})
        route_rows[-1].update(video_worse_than_baseline_windows=sum(r['video']['delta']['lpips']>0 for r in vr),
            trajectory_worse_than_baseline_windows=sum(r['trajectory']['top1_ade_m']>r['trajectory']['baseline_ade_m'] for r in tr),
            trajectory_ade_delta_range=[min((r['trajectory']['top1_ade_m']-r['trajectory']['baseline_ade_m'] for r in tr),default=None),max((r['trajectory']['top1_ade_m']-r['trajectory']['baseline_ade_m'] for r in tr),default=None)])
    perh=[]
    for j in range(8):
        rows=[r['frames'][j] for r in v if r['frames'][j]['timeliness_eligible']]
        perh.append({'horizon_s':(j+1)/10,'n':len(rows),'late_fraction':float(np.mean([r['publication_late'] for r in rows])) if rows else None,
                     'lateness_ms_mean':float(np.mean([r['publish_lateness_ms'] for r in rows])) if rows else None})
    pubs=[read(run/'publication'/(p['id']+'.json')) for p in predictions];pubs=[p for p in pubs if p]
    acks=[];frame_acks=[]
    ackfile=run/'display-acks.jsonl'
    if ackfile.exists():
        seen=set();seen_frames=set()
        for line in ackfile.read_text().splitlines():
            try:a=json.loads(line)
            except ValueError:continue
            if type(a.get('future_frame_index')) is not int or a['future_frame_index'] not in range(1,9):
                continue  # Legacy preload acknowledgements do not prove visible-frame display.
            key=(a.get('epoch'),a.get('sequence'))
            framekey=(*key,a.get('future_frame_index'))
            if a.get('future_frame_index') in range(1,9) and framekey not in seen_frames:
                seen_frames.add(framekey);frame_acks.append(a)
            if key in seen:continue
            seen.add(key);acks.append(a)
    ackmap={(a['epoch'],a['sequence'],a['future_frame_index']):a for a in frame_acks}
    for j,ph in enumerate(perh):
        delays=[];uncertainty=[]
        for row in v:
            frame=row['frames'][j];ack=ackmap.get((row['epoch'],row['sequence'],j+1))
            if not ack or not frame['timeliness_eligible']:continue
            arrival=read(run/'arrivals'/f'e{row["epoch"]:05d}'/f'{frame["frame_index"]:06d}.json')
            if not arrival:continue
            delays.append((ack['browser_display_server_estimate_unix']-arrival['source_due_at_unix'])*1000)
            uncertainty.append(ack['clock_uncertainty_ms'])
        ph.update(display_n=len(delays),display_late_fraction=float(np.mean(np.asarray(delays)>0)) if delays else None,
            display_lateness_ms_mean=float(np.maximum(0,delays).mean()) if delays else None,
            display_clock_uncertainty_ms_max=max(uncertainty,default=None))
    driver_lateness=[]
    for j,dt in enumerate(POLICY['driver_offsets_s']):
        rows=[r['trajectory']['timeliness'][j] for r in t if r['trajectory']['timeliness'][j]['timeliness_eligible']]
        driver_lateness.append({'horizon_s':dt,'n':len(rows),
            'late_fraction':float(np.mean([r['publication_late'] for r in rows])) if rows else None,
            'lateness_ms_mean':float(np.mean([r['publish_lateness_ms'] for r in rows])) if rows else None})
    initial=[]
    for epoch in sorted({p['epoch'] for p in predictions}):
        first=min((p for p in predictions if p['epoch']==epoch),key=lambda p:p['sequence'])
        files=sorted((run/'arrivals'/f'e{epoch:05d}').glob('*.json'))
        if not files:continue
        arrival=read(files[0])
        initial.append({'epoch':epoch,'clip':first['clip'],
            'driver_history_span_s':first['driver']['history_timestamp_s'][-1]-first['driver']['history_timestamp_s'][0],
            'first_observation_to_first_anchor_s':first['input_captured_at_unix']-arrival['captured_at_unix'],
            'first_observation_to_first_publish_s':read(run/'publication'/(first['id']+'.json'),{}).get('published_at_unix',first['produced_at_unix'])-arrival['captured_at_unix']})
    summary={'generated_at_unix':time.time(),'counts':{'predictions_total':len(predictions),
        'admitted':sum(p['evaluation_admitted'] for p in predictions),'paired_video':len(v),'paired_trajectory':len(t),
        'unique_windows':len({(r['route'],r['anchor_frame_index']) for r in v}),
        'unique_routes':len({r['route'] for r in v}),'replay_epochs':len({p['epoch'] for p in predictions}),
        'aggregate_duplicate_records_excluded':aggregate_duplicate_records,
        'repeated_windows':sum(p['evaluation_admission_reason']=='repeated_route_anchor' for p in predictions),
        'excluded_reasons':dict(Counter(p['evaluation_admission_reason'] for p in predictions if not p['evaluation_admitted'])),
        'missing_video':sum(r['video_status']=='missing' for r in records),'missing_trajectory':sum(r['trajectory_status']=='missing' for r in records),
        'waiting':sum(r['status']=='waiting' for r in records),
        'skipped_input_frames':sum(p.get('skipped_input_frames_since_previous') or 0 for p in predictions)},
        'video':video,'trajectory':trajectory,'routes':route_rows,
        'timing':{'end_to_end_seconds':distribution([p['timing']['end_to_end_seconds'] for p in predictions]),
            'cutoff_to_publish_ms':distribution([p['cutoff_to_publish_seconds']*1000 for p in pubs]),
            'scoring_seconds':distribution([r['timing']['scoring_seconds'] for r in records]),'per_horizon':perh,
            'driver_per_horizon':driver_lateness,'initial_history_collection':initial,
            'publication_to_display_estimate_ms':distribution([a['publication_to_display_estimate_seconds']*1000 for a in acks if a.get('publication_to_display_estimate_seconds') is not None]),
            'cutoff_to_display_estimate_ms':distribution([(a['browser_display_server_estimate_unix']-p['anchor_clock']['source_due_at_unix'])*1000 for a in acks for p in predictions if (a['epoch'],a['sequence'])==(p['epoch'],p['sequence'])]),
            'input_to_display_estimate_ms':distribution([a['input_to_display_estimate_seconds']*1000 for a in acks if a.get('input_to_display_estimate_seconds') is not None]),
            'display_note':'Browser callback estimate corrected by HTTP midpoint clock offset; RTT/2 uncertainty, not physical screen scanout. Overall first visible-frame ack per prediction; per-horizon only its actual frame callback. Older preload ACK without frame ID excluded from ALL display statistics.',
            'stage_seconds':{key:distribution([p['timing'][key] for p in predictions if key in p['timing']]) for key in
                ('input_preprocess_seconds','uve_seconds','driver_encoder_seconds','driver_head_seconds','seed_prior_seconds','condition_seconds','model_seconds','decode_seconds','postprocess_seconds','lossless_record_seconds','trace_overhead_seconds')},
            'warmups':read_jsonl(run/'warmups.jsonl'),
            'initial_history_note':'Each replay first needs 1.5s driver history (4 frames at0.5s). Source creation, first native frame and first prediction timestamps are in epochs/arrivals/predictions. Excluded from steady-state compute.'},
        'worst':[{'id':r['id'],'clip':r['clip'],'model_lpips':r['video']['model']['lpips'],'delta_lpips':r['video']['delta']['lpips']} for r in sorted(v,key=lambda r:r['video']['delta']['lpips'],reverse=True)[:8]],
        'worst_trajectory':[{'id':r['id'],'clip':r['clip'],'top1_ade_m':r['trajectory']['top1_ade_m'],
            'baseline_ade_m':r['trajectory']['baseline_ade_m'],
            'delta_ade_m':r['trajectory']['top1_ade_m']-r['trajectory']['baseline_ade_m']}
            for r in sorted(t,key=lambda r:r['trajectory']['top1_ade_m']-r['trajectory']['baseline_ade_m'],reverse=True)[:8]],
        'conclusions':{'video':'仅为已曝光开发片段的配对画质诊断。LPIPS改善不能证明运动正确。',
            'trajectory':'首选轨迹与过去CAN恒速基线同窗比较。参考来自融合定位估计。',
            'timeliness':'逐目标时刻检查发布迟到；暂停改变目标时钟的样本不计及时比例。',
            'architecture':'共用Depth Pro 2权重；两个分支分别编码。无共用同次特征、联合训练、轨迹控制生成。'},
        'statistics':'Deduplicate route+anchor. Quality metrics equal weight per route; within route equal weight per window. Timing all published predictions; horizon lateness admitted paired frames only.',
        'uncertainty_note':'当前仅两个已曝光行程。报告各行程与窗口波动，不给总体泛化置信区间。没有共同独立测试范围。'}
    write_json(run/'evaluation-summary.json',summary)
    index={'sampling_policy':POLICY['sampling'],'records':[{'id':r['id'],'clip':r['clip'],'route':r['route'],'epoch':r['epoch'],'sequence':r['sequence'],
        'anchor_elapsed_s':r['anchor_elapsed_s'],'status':r['status'],'video_status':r['video_status'],'trajectory_status':r['trajectory_status'],
        'model_lpips':r.get('video',{}).get('model',{}).get('lpips'),'baseline_lpips':r.get('video',{}).get('repeat_current',{}).get('lpips'),
        'top1_ade_m':r.get('trajectory',{}).get('top1_ade_m')} for r in sorted(records,key=lambda r:r['sequence'],reverse=True)]}
    write_json(run/'evaluation-index.json',index)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=RUN);p.add_argument('--once',action='store_true')
    args=p.parse_args();run=args.run.resolve();run.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(run/'scorer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    scorer=Scorer(run);stop=False
    def halt(*_):
        nonlocal stop;stop=True
    signal.signal(signal.SIGTERM,halt);signal.signal(signal.SIGINT,halt)
    known={};records={}
    while not stop:
        for path in sorted((run/'predictions').glob('*.json')):
            if path.stem not in known:known[path.stem]=read(path)
        for key,pred in known.items():
            if not pred['evaluation_admitted']:continue
            if key in records and records[key]['status']!='waiting':continue
            try:
                result=scorer.update(pred)
                if result:records[key]=result
            except Exception as error:
                result={'id':key,**{k:pred[k] for k in ('sequence','epoch','clip','route')},
                    'anchor_frame_index':pred['frame_index'],'anchor_elapsed_s':pred['source_elapsed_s'],
                    'status':'missing','video_status':'missing','trajectory_status':'missing','message':f'核验拒绝：{type(error).__name__}: {error}',
                    'timing':{'scoring_seconds':0.},'error':True}
                write_json(run/'evaluations'/(key+'.json'),result);records[key]=result
                print(json.dumps(result,ensure_ascii=False),flush=True)
        summarize(run,list(known.values()),list(records.values()))
        write_json(run/'scorer-status.json',{'state':'running','heartbeat_unix':time.time(),'predictions':len(known),'evaluations':len(records)})
        if args.once:break
        time.sleep(.5)

if __name__=='__main__':main()
