"""Posthoc dev-only horizon and photometric-change diagnostics, no acceptance gate.

The default metrics stage reads only audited JSON. --motion additionally reads
saved audited dev pixels; no model, test payload, cache tensor or training edit.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

BASE='deterministic_residual2048_t0.5'
REPEAT='repeat_current'
SOURCE_MODES={
 'deterministic-residual-evaluation-2048':(REPEAT,'frozen_base','incumbent','static_prior_decode',BASE),
 'deterministic-residual-blend-2048':('residual2048_alpha0.25','residual2048_alpha0.5','residual2048_alpha0.75'),
 'deterministic-residual-ablations-2048':(BASE+'__zero_uve',BASE+'__wrong_uve',BASE+'__zero_motion')}
METRICS=('lpips','ssim','psnr_db')
MOTION_MODES=(BASE,'static_prior_decode','residual2048_alpha0.25','residual2048_alpha0.5','residual2048_alpha0.75',BASE+'__zero_uve',BASE+'__wrong_uve',BASE+'__zero_motion')


def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(2<<20),b''):h.update(chunk)
 return h.hexdigest()


def save(path,value):
 path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists():raise FileExistsError(path)
 temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');temp.replace(path)


def load_sources(run):
 bindings={};rows={};audits={}
 for name,modes in SOURCE_MODES.items():
  folder=run/name;a=json.loads((folder/'audit.json').read_text());r=json.loads((folder/'results.json').read_text())
  if a['status']!='passed' or a['windows']!=32:raise ValueError('Require passed32dev audit')
  for key,file in (('results','results.json'),('plan','plan.json'),('rows','rows.jsonl')):
   if digest(folder/file)!=a['source_sha256'][key]:raise ValueError('Audited JSON changed')
  bindings[name]={k:digest(folder/f) for k,f in (('audit','audit.json'),('results','results.json'),('plan','plan.json'),('rows','rows.jsonl'))}
  audits[name]=a
  for row in r['rows']:
   if row['mode'] not in modes:continue
   if row['partition']!='dev' or row['evaluated_frame_indices']!=list(range(1,9)):raise ValueError('Wrong metric cohort')
   for metric in METRICS:
    curve=np.asarray(row[metric+'_per_frame'],np.float64)
    if curve.shape!=(8,) or not np.isfinite(curve).all() or abs(curve.mean()-row[metric])>1e-12:raise ValueError('Wrong metric curve')
   key=(row['sample_id'],row['mode'])
   if key in rows:raise ValueError('Duplicate selected record')
   rows[key]={**row,'source':name}
 ids=sorted(s for s,m in rows if m==BASE)
 if len(ids)!=32 or len({rows[s,BASE]['route'] for s in ids})!=4:raise ValueError('Require32windows4routes')
 for modes in SOURCE_MODES.values():
  for mode in modes:
   if sorted(s for s,m in rows if m==mode)!=ids:raise ValueError('Incomplete mode')
   for sid in ids:
    if any(rows[sid,mode][k]!=rows[sid,BASE][k] for k in ('route','recording_day')):raise ValueError('Different grouping')
 return rows,ids,bindings,audits


def aggregate(rows,ids,mode,metric,control=None):
 array=np.asarray([rows[sid,mode][metric+'_per_frame'] for sid in ids],np.float64)
 if control:array-=np.asarray([rows[sid,control][metric+'_per_frame'] for sid in ids],np.float64)
 return {'per_future_frame':array.mean(axis=0).tolist(),'first_four':float(array[:,:4].mean()),'last_four':float(array[:,4:].mean()),'all_eight':float(array.mean()),
  'windows_positive_all_eight':int((array.mean(axis=1)>0).sum()) if control else None}


def summarize_metrics(rows,ids):
 routes=sorted({rows[s,BASE]['route'] for s in ids})
 groups={'all_equal_windows':ids,**{route:[s for s in ids if rows[s,BASE]['route']==route] for route in routes}}
 output={}
 for group,samples in groups.items():
  output[group]={'windows':len(samples),'modes':{mode:{metric:{'absolute':aggregate(rows,samples,mode,metric),
   'minus_repeat':aggregate(rows,samples,mode,metric,REPEAT),'minus_residual':aggregate(rows,samples,mode,metric,BASE)} for metric in METRICS}
   for modes in SOURCE_MODES.values() for mode in modes}}
 return output


def rank(values):
 values=np.asarray(values);order=np.argsort(values,kind='stable');r=np.empty(len(values),np.float64);i=0
 while i<len(order):
  j=i+1
  while j<len(order) and values[order[j]]==values[order[i]]:j+=1
  r[order[i:j]]=(i+j-1)/2+1;i=j
 return r


def corr(x,y):
 x,y=np.asarray(x,np.float64),np.asarray(y,np.float64)
 if len(x)<2 or np.ptp(x)==0 or np.ptp(y)==0:return {'n':len(x),'pearson':None,'spearman':None}
 return {'n':len(x),'pearson':float(np.corrcoef(x,y)[0,1]),'spearman':float(np.corrcoef(rank(x),rank(y))[0,1])}


def change(video,current):
 x=video.astype(np.float32)/np.float32(255);o=current.astype(np.float32)/np.float32(255)
 previous=np.concatenate([o[None],x[1:-1]],axis=0)
 rms=lambda d:np.sqrt(np.mean(np.square(d),axis=(1,2,3),dtype=np.float64))
 return {'from_current_rms':rms(x[1:]-o),'successive_rms':rms(x[1:]-previous)}


def motion(run,rows,ids,audits):
 hashes={};records=[]
 def rgb(source,relative,field,expected=None):
  path=run/source/relative;sha=digest(path)
  if sha!=audits[source]['raw_artifact_sha256'][relative] or (expected and sha!=expected):raise ValueError('Audited RGB changed')
  hashes[source+'/'+relative]=sha
  with np.load(path,allow_pickle=False) as values:value=values[field]
  if value.dtype!=np.uint8 or value.shape!=(9,256,448,3):raise ValueError('RGB shape')
  return value
 main=next(iter(SOURCE_MODES))
 for i,sid in enumerate(ids):
  repeat=rows[sid,REPEAT];rep=rgb(main,repeat['raw_file'],'prediction',repeat['raw_sha256'])
  if not np.all(rep==rep[:1]):raise ValueError('Repeat is not current observation')
  truth=rgb(main,f'raw/{sid}__truth.npz','truth')
  if not np.array_equal(truth[0],rep[0]):raise ValueError('Current observation differs')
  tc=change(truth,rep[0]);base=rows[sid,BASE]
  for mode in MOTION_MODES:
   row=rows[sid,mode];pred=rgb(row['source'],row['raw_file'],'prediction',row['raw_sha256']);pc=change(pred,rep[0])
   records.append({'sample_id':sid,'route':row['route'],'mode':mode,
    'lpips_minus_repeat_per_frame':(np.asarray(row['lpips_per_frame'])-repeat['lpips_per_frame']).tolist(),
    'lpips_minus_residual_per_frame':(np.asarray(row['lpips_per_frame'])-base['lpips_per_frame']).tolist(),
    **{key:value.tolist() for key,value in pc.items()},**{'truth_'+key:value.tolist() for key,value in tc.items()},
    'from_current_minus_truth_rms':(pc['from_current_rms']-tc['from_current_rms']).tolist()})
  if (i+1)%8==0:print(json.dumps({'motion_windows':i+1}),flush=True)
 summary={};routes=sorted({r['route'] for r in records})
 for group in ('all',*routes):
  summary[group]={}
  for mode in MOTION_MODES:
   rs=[r for r in records if r['mode']==mode and (group=='all' or r['route']==group)]
   curves={key:np.mean([r[key] for r in rs],axis=0) for key in ('from_current_rms','successive_rms','truth_from_current_rms','truth_successive_rms','from_current_minus_truth_rms','lpips_minus_repeat_per_frame','lpips_minus_residual_per_frame')}
   summary[group][mode]={'curves':{k:v.tolist() for k,v in curves.items()},'means':{k:float(v.mean()) for k,v in curves.items()},
    'ratio_of_means_from_current_to_truth':float(curves['from_current_rms'].mean()/curves['truth_from_current_rms'].mean()),
    'per_window_mean_associations':{k:corr([np.mean(r[k]) for r in rs],[np.mean(r['lpips_minus_repeat_per_frame']) for r in rs]) for k in ('from_current_rms','successive_rms','from_current_minus_truth_rms')}}
 return {'records':records,'summary':summary,'raw_artifact_sha256':hashes}


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--motion',action='store_true');a=p.parse_args()
 start=time.monotonic();run=a.run.resolve();out=a.out.resolve();rows,ids,bindings,audits=load_sources(run)
 identity={'code_sha256':digest(Path(__file__)),'sources':bindings}
 settings={'future_frames':list(range(1,9)),'nominal_query_times_s':[i/10 for i in range(1,9)],'groups':'fixed first4/last4 and full8, per-route then all32(equal8windows/route)',
  'change':'uint8->FP32[0,1], FP32 subtraction/square and FP64 mean sqrt; from real current and successive predicted frames (first predecessor is real current)',
  'correlations':'Pearson and average-tie Spearman across32 window means and separately8 windows/route, each mode independently; descriptive and clustered, no p-values',
  'raw_policy':'Audited32dev only, no cache/model/test. Existing scores reused; RGB change is photometric, not optical flow or displacement.',
  'origin':'Posthoc after inspecting residual quality, blends/ablations and dark-route preview; not preregistered or a new success gate'}
 if not a.motion:
  save(out/'plan.json',{'schema':'miniworld-residual-horizon-plan-v1','created_utc':datetime.now(timezone.utc).isoformat(),'identity':identity,'settings':settings,'command':sys.argv,'motion_pixels_read':False})
  result={'schema':'miniworld-residual-horizon-metrics-v1','status':'complete','identity':identity,'settings':settings,'groups':summarize_metrics(rows,ids),'elapsed_seconds':time.monotonic()-start,'gpu_used':False,'test_read':False,'pixels_read':False,'acceptance_gate_changed':False}
  save(out/'metrics.json',result)
 else:
  plan=json.loads((out/'plan.json').read_text())
  if plan['identity']!=identity or plan['settings']!=settings:raise ValueError('Diagnostic plan changed')
  result={'schema':'miniworld-residual-horizon-motion-v1','status':'complete','identity':identity,'settings':settings,**motion(run,rows,ids,audits),'elapsed_seconds':time.monotonic()-start,'gpu_used':False,'test_read':False,'acceptance_gate_changed':False}
  save(out/'motion.json',result)
 print(json.dumps({'status':'complete','stage':'motion' if a.motion else 'metrics','seconds':result['elapsed_seconds']}),flush=True)

if __name__=='__main__':main()
