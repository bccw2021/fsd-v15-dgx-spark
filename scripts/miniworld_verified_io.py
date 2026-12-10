"""Observed-frame evidence and immutable inference records; no label/model imports."""
from __future__ import annotations
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
from run_miniworld_online import write_json

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'runs/miniworld-verified-online-20261208'
POLICY = {'schema':'miniworld-online-evaluation-plan-v1',
 'scope':'Two existing development clips; diagnostic online replay, not an independent joint test',
 'sampling':'First published prediction in each 4-second source-time slot; at most 256 unique route/anchor windows; duplicate replay windows excluded from aggregate',
 'slot_seconds':4.,'max_unique_windows':256,'seed':17,
 'video_offsets_s':[i/10 for i in range(1,9)],'driver_offsets_s':[i/2 for i in range(1,9)],
 'alignment_tolerance_s':.025,'video_size_hw':[256,448],
 'video_baseline':'repeat current observed RGB; identical target timestamps and crop',
 'trajectory_baseline':'latest-past CAN constant forward speed at nominal model horizons; actual-dt diagnostic separately',
 'metrics':{'lpips':'SqueezeNet v0.1 package0.1.4; RGB float32 [0,1] normalized by package; lower better; dimensionless',
 'ssim':'RGB mean; Gaussian11 sigma1.5; population covariance; valid centers; data_range1; higher better; dimensionless',
 'psnr_db':'float64 mean pixel squared error on RGB [0,1]; -10log10(max(MSE,1e-12)); capped120dB; higher better'},
 'acceptance':{'pairing':'All paired target IDs and timestamps exact under tolerance; unavailable labels explicitly missing',
 'causality':'No future labels in inference input; source-clock arrival evidence gates evaluator',
 'quality':'Descriptive candidate-minus-baseline per route; no generalization pass from exposed clips',
 'timeliness':'Per-target publication/display lateness; 0.8s full-video horizon is not a first-frame deadline',
 'architecture':'Report actual shared weights / separate features, no joint training or trajectory-conditioned video'},
 'route_statistics':'Deduplicate route+anchor; equal weight per route; bootstrap only descriptive, two routes insufficient for population conclusions',
 'preservation':'Keep all admitted lossless predictions and all observed source RGB; display JPEGs are not scoring inputs',
 'future_reference_policy':'Separate CPU evaluator only; video requires arrival record; trajectory requires same-epoch source reached anchor+80'}

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()

def array_digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def freeze_plan(run):
    run=Path(run);run.mkdir(parents=True,exist_ok=True)
    p=run/'evaluation-plan.json'
    if p.exists():
        if json.loads(p.read_text())['policy']!=POLICY: raise ValueError('Evaluation policy changed')
    else: write_json(p,{'policy':POLICY,'frozen_unix':time.time(),'source_sha256':digest(__file__)})
    return digest(p)

def save_npz(path,**arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f: np.savez_compressed(f,**arrays)
    tmp.replace(path)

def save_png(path,a):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    Image.fromarray(np.asarray(a,dtype=np.uint8)).save(tmp,format='PNG',compress_level=1)
    tmp.replace(path)

class ObservationRecorder:
    """Called only after replay deadline, before observation enters model history."""
    def __init__(self,run):
        self.run=Path(run);self.saved={};self.raw_hashes={};self.opened=set()
    def begin(self,epoch,metadata):
        if (self.run/'epochs'/f'e{epoch:05d}.json').exists():
            raise ValueError('Cannot overwrite an existing replay epoch')
        self.opened.add(epoch)
        write_json(self.run/'epochs'/f'e{epoch:05d}.json',{'epoch':epoch,'state':'open','source':metadata,'reached_frame_index':-1})
    def record(self,obs):
        ep=self.run/'epochs'/f'e{obs["epoch"]:05d}.json'
        state=json.loads(ep.read_text())
        if state['state']!='open' or obs['frame_index']<=state['reached_frame_index']:
            raise ValueError('Closed epoch or non-increasing native frame')
        if any(state['source'][k]!=obs[k] for k in ('clip','route')):
            raise ValueError('Source identity mismatch')
        key=(obs['clip'],obs['frame_index'])
        raw_hash=array_digest(obs['rgb'])
        if key in self.raw_hashes and self.raw_hashes[key]!=raw_hash:
            raise ValueError('Same source frame decoded differently')
        file=self.run/'observations'/obs['clip']/f'{obs["frame_index"]:06d}.npy'
        if key not in self.saved:
            file.parent.mkdir(parents=True,exist_ok=True)
            if not file.exists():
                tmp=file.with_suffix('.tmp')
                with tmp.open('wb') as f: np.save(f,obs['rgb'],allow_pickle=False)
                tmp.replace(file)
            elif not np.array_equal(np.load(file,allow_pickle=False),obs['rgb']):
                raise ValueError('Same source frame decoded differently')
            self.saved[key]=digest(file)
            self.raw_hashes[key]=raw_hash
        row={k:obs[k] for k in ('clip','route','epoch','frame_index','timestamp_s','source_elapsed_s',
             'captured_at_unix','source_due_at_unix','captured_monotonic','source_due_monotonic',
             'pause_total_seconds','input_preprocess_seconds','clock_lateness_seconds')}
        row.update(rgb_file=str(file.relative_to(self.run)),rgb_sha256=self.saved[key])
        write_json(self.run/'arrivals'/f'e{obs["epoch"]:05d}'/f'{obs["frame_index"]:06d}.json',row)
        state.update(reached_frame_index=obs['frame_index'],last_arrival=row)
        write_json(ep,state)
    def close(self,epoch,reason):
        ep=self.run/'epochs'/f'e{epoch:05d}.json'
        if ep.exists():
            state=json.loads(ep.read_text());state.update(state='closed',reason=reason,closed_unix=time.time())
            write_json(ep,state)

class Admission:
    def __init__(self): self.slots=set();self.windows=set();self.count=0
    def choose(self,clip,route,epoch,frame,elapsed):
        slot=(epoch,int(elapsed//POLICY['slot_seconds']))
        if slot in self.slots:return False,'not_first_prediction_in_4s_slot'
        self.slots.add(slot)
        key=(route,frame)
        if key in self.windows:return False,'repeated_route_anchor'
        if self.count>=POLICY['max_unique_windows']:return False,'predeclared_256_window_limit'
        self.windows.add(key);self.count+=1
        return True,'admitted'

class EncoderTrace:
    """Instrument real encoder calls; preserve original mathematical operations."""
    def __init__(self,encoder):
        self.encoder=encoder;self.original=encoder.encode;self.counter=0
        self.rows=[];self.consumer='unset';self.frames=[];self.at=0;self.overhead=0.
    def install(self):
        def encode(*args,**kwargs):
            out=self.original(*args,**kwargs)
            started=time.perf_counter();self.counter+=1
            taps,grid=out;last=taps[-1].detach().float().cpu().numpy()
            cache=args[1] if len(args)>1 else kwargs.get('kv_cache',kwargs.get('cache'))
            row={'call_id':self.counter,'consumer':self.consumer,
                 'frame_index':self.frames[self.at] if self.at<len(self.frames) else None,
                 'input_shape':list(args[0].shape),'last_tap_shape':list(last.shape),
                 'grid':list(grid),'kv_cache_used':cache is not None,'last_tap_sha256':array_digest(last),
                 'encoder_object_id':id(self.encoder)}
            self.rows.append(row);self.at+=1;self.overhead+=time.perf_counter()-started
            return out
        self.encoder.encode=encode
    def begin(self): self.rows=[];self.overhead=0.;self.driver_input=None
    def phase(self,name,frames): self.consumer=name;self.frames=frames;self.at=0
    def attach_driver(self,model):
        original=model.sample
        def sample(batch,*args,**kwargs):
            start=time.perf_counter()
            feature=batch['rgb'].detach().float().cpu().numpy()
            self.driver_input={'shape':list(feature.shape),'sha256':array_digest(feature),
                'producer_call_ids':[r['call_id'] for r in self.rows if r['consumer']=='driver'],
                'consumer':'RoadNavDP.sample batch.rgb'}
            self.overhead+=time.perf_counter()-start
            return original(batch,*args,**kwargs)
        model.sample=sample
    def result(self,condition,driver):
        if self.driver_input is None:raise ValueError('No current driver consumer feature trace')
        return {'calls':list(self.rows),'shared_encoder_object':True,'shared_features':False,
            'video_consumer':'MiniWorld: latest streaming feature repeated over forecast latent slots',
            'driver_consumer':'RoadNavDP: four separate independent taps pooled to 2x4 grid',
            'video_condition_shape':list(condition.shape),
            'video_condition_sha256':array_digest(condition.detach().float().cpu().numpy()),
            'driver_feature_shape':self.driver_input['shape'],'driver_input':dict(self.driver_input),
            'trace_seconds':self.overhead,'trace_overhead_included_in_inference':True,
            'joint_training':False,'planned_trajectory_controls_video':False,
            'video_pose_condition':'past CAN constant straight motion; not selected driving trajectory'}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=RUN)
    print(freeze_plan(p.parse_args().run))
