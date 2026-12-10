"""Freeze a delivery snapshot without changing continuously updated online results."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(values):return {'n':len(values),'median':float(np.median(values)),'p95':float(np.percentile(values,95))} if values else {'n':0,'median':None,'p95':None}

def snapshot(run):
    out=run/'delivery-summary.json'
    if out.exists():raise FileExistsError('Preserve the existing delivery snapshot')
    predictions=[read(f) for f in sorted((run/'predictions').glob('*.json'))]
    records=[];files={};seen=set()
    for p in predictions:
        path=run/'evaluations'/(p['id']+'.json')
        if not p['evaluation_admitted'] or not path.exists():continue
        r=read(path);key=(r['route'],r['anchor_frame_index'])
        if key in seen:continue
        seen.add(key);records.append(r)
        if r['status']!='waiting':files[str(path.relative_to(run))]=sha(path)
    video=[r for r in records if r['video_status']=='paired'];traj=[r for r in records if r['trajectory_status']=='paired']
    routes=sorted({r['route'] for r in records})
    def avg(rows,fn):
        return float(np.mean([np.mean([fn(r) for r in rows if r['route']==route]) for route in routes if any(r['route']==route for r in rows)])) if rows else None
    rows=[]
    for route in routes:
        vr=[r for r in video if r['route']==route];tr=[r for r in traj if r['route']==route]
        rows.append({'route':route,'clip':next(r['clip'] for r in records if r['route']==route),
            'video_windows':len(vr),'trajectory_windows':len(tr),
            'source_anchor_frame_range':[min(r['anchor_frame_index'] for r in records if r['route']==route),max(r['anchor_frame_index'] for r in records if r['route']==route)],
            'model_lpips':avg(vr,lambda r:r['video']['model']['lpips']),
            'baseline_lpips':avg(vr,lambda r:r['video']['repeat_current']['lpips']),
            'model_ade_m':avg(tr,lambda r:r['trajectory']['top1_ade_m']),
            'baseline_ade_m':avg(tr,lambda r:r['trajectory']['baseline_ade_m']),
            'video_worse_windows':sum(r['video']['delta']['lpips']>0 for r in vr),
            'trajectory_worse_windows':sum(r['trajectory']['top1_ade_m']>r['trajectory']['baseline_ade_m'] for r in tr)})
    publications=[read(run/'publication'/(p['id']+'.json')) for p in predictions if (run/'publication'/(p['id']+'.json')).exists()]
    result={'created_utc':datetime.now(timezone.utc).isoformat(),'schema':'miniworld-verified-delivery-snapshot-v1',
        'run':str(run),'last_prediction_sequence':max(p['sequence'] for p in predictions),
        'video_windows':len(video),'trajectory_windows':len(traj),'routes':rows,
        'unique_routes':len(routes),'independent_joint_test_routes':0,
        'counts':{'published':len(predictions),'replay_epochs':len({p['epoch'] for p in predictions}),
            'admitted':len(records),'waiting':sum(r['status']=='waiting' for r in records),
            'missing_video':sum(r['video_status']=='missing' for r in records),
            'missing_trajectory':sum(r['trajectory_status']=='missing' for r in records),
            'excluded':dict(Counter(p['evaluation_admission_reason'] for p in predictions if not p['evaluation_admitted']))},
        'video':{n:{m:avg(video,lambda r,n=n,m=m:r['video'][n][m]) for m in ('ssim','lpips','psnr_db')} for n in ('model','repeat_current')},
        'trajectory':{k:avg(traj,lambda r,k=k:r['trajectory'][k]) for k in ('top1_ade_m','top1_fde_m','baseline_ade_m','baseline_fde_m')},
        'timing':{'end_to_end_seconds':stats([p['timing']['end_to_end_seconds'] for p in predictions]),
            'cutoff_to_publish_seconds':stats([p['cutoff_to_publish_seconds'] for p in publications]),
            'per_horizon':[]},
        'video_ids':[r['id'] for r in video],'trajectory_ids':[r['id'] for r in traj],
        'statistics':'先在完整行程内对不同锚点窗口平均，再对两个行程等权平均。重播同route+anchor去重。两条均已曝光，不是独立测试。时延统计全部已发布预测；逐时域仅已配对且无暂停改变时钟的窗口。',
        'independent_audit':{k:read(run/'independent-audit.json')[k] for k in ('status','checks','windows','max_absolute_error','limitations')},
        'conclusions':{'video':'在已曝光日夜片段上作配对画质诊断；保留较差窗口；不能证明运动正确或独立泛化。',
            'trajectory':'模型按自身分数选首选，基线只用过去CAN。融合定位是参考估计，不是独立精密真值。',
            'timeliness':'真实逐目标发布迟到决定是否及时，动画帧率不作性能证据。',
            'architecture':'共用权重但分别编码。未实现共用同次特征、联合训练、驾驶规划控制生成、条件均值流和实车控制；深度精度未验证。'},
        'artifact_sha256':files}
    for j in range(8):
        frames=[r['frames'][j] for r in video if r['frames'][j]['timeliness_eligible']]
        result['timing']['per_horizon'].append({'horizon_s':(j+1)/10,'n':len(frames),
            'late_fraction':float(np.mean([f['publication_late'] for f in frames])) if frames else None,
            'lateness_ms':stats([f['publish_lateness_ms'] for f in frames])})
    for name in ('launch.json','scorer-launch.json','evaluation-plan.json','evidence.json','data-independence.json','runtime-evidence.json','independent-audit.json','control-validation.json'):
        if (run/name).exists():result['artifact_sha256'][name]=sha(run/name)
    code=['run_miniworld_verified_online.py','miniworld_verified_io.py','score_miniworld_verified_online.py','miniworld_online_ground_truth.py','serve_miniworld_verified.py','miniworld_verified_ui.html','audit_miniworld_verified_online.py','build_miniworld_online_evidence.py',Path(__file__).name]
    result['code_sha256']={'scripts/'+n:sha(ROOT/'scripts'/n) for n in code}
    result['weights']=read(run/'launch.json')['candidate']
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ('video_windows','trajectory_windows','video','trajectory','timing')},ensure_ascii=False,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=ROOT/'runs/miniworld-verified-online-20261208')
    snapshot(p.parse_args().run.resolve())
