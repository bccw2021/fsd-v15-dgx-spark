"""Isolated native14 / pool8 cache from ONE frozen encoder pass per source RGB."""
import argparse,copy,gzip,io,json,os,re,shutil,sys,tarfile,time
from collections import OrderedDict
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from PIL import Image
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.depthpro2_uve import DepthPro2UVE
from scripts.navdp_intern_data import CAMERAS,digest,letterbox,save_json
from scripts.prepare_navdp_intern import HashReader

def eligible(records,data):
 result={}
 for e in records:
  valid=np.load(data/e['path']/'valid.npy',mmap_mode='r')
  for c,cam in enumerate(CAMERAS):
   frames=set(e['pair_frames'][c])
   # Include valid preceding source frames required by the shared dataset API.
   frames.update(f-1 for f in e['pair_frames'][c] if f>0 and valid[f-1,c].all())
   result[(e['episode'],cam)]=sorted(frames)
 return result

def prepare_scene(scene,records,args,model,signature):
 out=args.output;marker=out/'scene-records'/f'{scene}.json';base=args.data
 if marker.exists():
  record=json.loads(marker.read_text())
  assert record['signature']==signature
  for p,h in record['file_sha256'].items():assert digest(out/p)==h,p
  return record
 staging=out/'staging'/scene
 if staging.exists():
  staging.rename(staging.with_name(scene+'-interrupted-'+str(time.time_ns())))
 staging.mkdir(parents=True);needed=eligible(records,base);seen={k:set() for k in needed}
 frames={e['episode']:e['frames'] for e in records};opened=OrderedDict();pending=[];input_hash=__import__('hashlib').sha256();calls=0;encoded=0;max_rms=0.
 def mapped(path):
  if path not in opened:opened[path]=np.load(path,mmap_mode='r+')
  opened.move_to_end(path)
  while len(opened)>20:
   _,a=opened.popitem(last=False);a.flush();a._mmap.close()
  return opened[path]
 for (ep,cam),fs in needed.items():
  folder=staging/f'{ep:06d}'/cam;folder.mkdir(parents=True)
  for grid in [8,14]:
   a=np.lib.format.open_memmap(folder/f'grid{grid}.npy',mode='w+',dtype=np.float16,shape=(frames[ep],grid*grid,384));a.flush();a._mmap.close()
 record_map={e['episode']:e for e in records}
 def flush():
  nonlocal calls,encoded,max_rms
  if not pending:return
  rgb=torch.as_tensor(np.stack([v[2] for v in pending]),device=args.device)
  with torch.no_grad():
   pooled,taps,shape=model(rgb,grid=8,return_taps=True)
  assert tuple(shape)==(14,14) and taps[-1].shape[1:]==(196,384)
  native=taps[-1];assert torch.isfinite(pooled).all() and torch.isfinite(native).all()
  # Pool in FP32 before storing either grid in FP16.
  check=torch.nn.functional.adaptive_avg_pool2d(native.transpose(1,2).reshape(-1,384,14,14),(8,8)).flatten(2).transpose(1,2)
  assert torch.equal(check,pooled)
  values={8:pooled.cpu().numpy().astype(np.float16),14:native.cpu().numpy().astype(np.float16)}
  assert all(np.isfinite(x).all() for x in values.values())
  for i,((ep,cam),f,_) in enumerate(pending):
   for grid in [8,14]:mapped(staging/f'{ep:06d}'/cam/f'grid{grid}.npy')[f]=values[grid][i]
   # Every re-encoded source is checked against the existing verified 8x8 cache.
   ref=np.load(record_map[ep]['features'][cam]['path'],mmap_mode='r')[f].astype(np.float32)
   v=values[8][i].astype(np.float32);rms=float(np.sqrt(np.mean((v-ref)**2)/(np.mean(ref**2)+1e-12)));max_rms=max(max_rms,rms)
   if rms>.002:raise ValueError(f'Existing feature contract drift {ep}/{cam}/{f}: {rms}')
   seen[(ep,cam)].add(f)
  encoded+=len(pending);calls+=1;pending.clear()
  if calls%25==0:
   save_json(out/'progress.json',{'phase':'encoding','scene':scene,'source_frames_encoded_in_scene':encoded,'source_frames_planned_in_scene':sum(map(len,needed.values())),'encoding_calls_in_scene':calls,'at':datetime.now(timezone.utc).isoformat()})
 archive=args.snapshot/'vln_ce/traj_data/r2r'/f'{scene}.tar.gz'
 with open(archive,'rb') as raw:
  hashed=HashReader(raw)
  with gzip.GzipFile(fileobj=hashed) as gz,tarfile.open(fileobj=gz,mode='r|') as tar:
   for member in tar:
    if not member.isfile():continue
    name=Path(member.name);m=re.fullmatch(r'observation.images.rgb.(.+)',name.parent.name)
    if not m or m[1] not in CAMERAS:continue
    fmatch=re.fullmatch(r'episode_(\d+)_(\d+)\.(jpg|png)',name.name)
    if not fmatch:raise ValueError(name)
    ep,f=map(int,fmatch.groups()[:2]);key=(ep,m[1])
    if key not in needed or f not in needed[key]:continue
    if f in seen[key] or any(k==key and idx==f for k,idx,_ in pending):raise ValueError('Duplicate source member')
    payload=tar.extractfile(member).read();input_hash.update(f'{ep}/{m[1]}/{f}:'.encode());input_hash.update(payload)
    with Image.open(io.BytesIO(payload)) as image:
     assert image.size==(640,480);rgb=letterbox(image.convert('RGB'))
    pending.append((key,f,rgb))
    if len(pending)>=args.batch_size:flush()
   while gz.read(8<<20):pass
  while hashed.read(8<<20):pass
  source_sha=hashed.hash.hexdigest()
 expected=json.loads((base/'scene-records'/f'{scene}.json').read_text())['source_sha256']
 assert source_sha==expected,'Raw archive changed'
 flush()
 assert all(seen[k]==set(v) for k,v in needed.items()),'Missing eligible RGB'
 for a in opened.values():a.flush();a._mmap.close()
 opened.clear()
 dest=out/'scenes'/scene;dest.parent.mkdir(exist_ok=True)
 if dest.exists():raise FileExistsError(dest)
 os.replace(staging,dest)
 hashes={str(p.relative_to(out)):digest(p) for p in sorted(dest.rglob('grid*.npy'))}
 result={'scene':scene,'signature':signature,'frames_encoded':encoded,'encoder_calls':calls,'same_pass_grids':[8,14],'original8_max_relative_RMS':max_rms,'raw_archive_sha256':source_sha,'encoded_source_payload_sha256':input_hash.hexdigest(),'file_sha256':hashes}
 save_json(marker,result);return result

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--snapshot',type=Path,required=True)
 p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--batch-size',type=int,default=16);p.add_argument('--scene-limit',type=int,default=0);p.add_argument('--preflight-only',action='store_true');args=p.parse_args()
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 original=json.loads((args.data/'manifest.json').read_text());assert original['all_cached_scenes'];records=[e for e in original['episodes'] if not e.get('duplicate_of')]
 scenes=list(dict.fromkeys(e['scene'] for e in records));chosen=scenes[:args.scene_limit or len(scenes)];records=[e for e in records if e['scene'] in chosen]
 sizes=sum(e['frames']*5 for e in records);source_count=0
 for scene in chosen:source_count+=sum(map(len,eligible([e for e in records if e['scene']==scene],args.data).values()))
 cache_bytes=sizes*(64+196)*384*2+len(records)*5*2*128;extra_bytes=12*2**30;free=shutil.disk_usage(args.output.parent).free
 plan={'unique_source_frames_to_encode':source_count,'allocated_source_frame_slots':sizes,'scenes':len(chosen),'pairs_by_split':{s:sum(sum(map(len,e['pair_frames'])) for e in records if e['split']==s) for s in ['train','val']},'feature_cache_GiB':cache_bytes/2**30,'evaluation_checkpoints_margin_GiB':extra_bytes/2**30,'free_GiB':free/2**30,'projected_remaining_GiB':(free-cache_bytes-extra_bytes)/2**30,'reserve_GiB':60,'original_manifest_sha256':digest(args.data/'manifest.json'),'encoding':'FP32 frozen DepthPro2-S; native14 and FP32 adaptive pool8 from same single-image-independent forward; FP16 storage','preprocessing':'original raw RGB -> identical 224x224 letterbox, ImageNet normalization; TF32 off','command':[sys.executable,*sys.argv]}
 if free-cache_bytes-extra_bytes<60*2**30:raise RuntimeError('Insufficient budget for 60 GiB reserve')
 args.output.mkdir(parents=True,exist_ok=True);save_json(args.output/'storage-preflight.json',plan);print(json.dumps(plan),flush=True)
 if args.preflight_only:return
 model=DepthPro2UVE().to(args.device).eval();signature=model.signature();assert signature['weights_sha256']==original['uve_identity']['weights_sha256'];assert signature['config_sha256']==original['uve_identity']['weights_config_sha256'];signature['source_sha256']=digest(__file__)
 save_json(args.output/'encoder-signature.json',signature);done=[];start=time.monotonic()
 for scene in chosen:
  if shutil.disk_usage(args.output).free<60*2**30:raise RuntimeError('Disk reserve reached')
  done.append(prepare_scene(scene,[e for e in records if e['scene']==scene],args,model,signature))
  save_json(args.output/'progress.json',{'phase':'encoding','completed_scenes':len(done),'total_scenes':len(chosen),'source_frames_completed':sum(d['frames_encoded'] for d in done),'elapsed_seconds':time.monotonic()-start});print(json.dumps({'completed_scenes':len(done),'total_scenes':len(chosen)}),flush=True)
 hashes={k:v for d in done for k,v in d['file_sha256'].items()}
 for grid in [8,14]:
  manifest=copy.deepcopy(original);manifest['episodes']=copy.deepcopy(records);manifest['feature_grid']=grid;manifest['grid_study']={'source_manifest_sha256':plan['original_manifest_sha256'],'encoder_signature':signature,'paired_grids':[8,14],'preparation_sha256':digest(__file__)};manifest['all_cached_scenes']=len(chosen)==49
  for e in manifest['episodes']:
   e['path']=str((args.data/e['path']).resolve())
   for cam in CAMERAS:
    rel=f"scenes/{e['scene']}/{e['episode']:06d}/{cam}/grid{grid}.npy";e['features'][cam]={'path':str((args.output/rel).resolve()),'sha256':hashes[rel]}
  if args.scene_limit:
   manifest['coverage']={s:{'scenes':len({e['scene'] for e in records if e['split']==s}),'paired_frames':plan['pairs_by_split'][s]} for s in ['train','val']}
  save_json(args.output/f'data{grid}/manifest.json',manifest)
 save_json(args.output/'summary.json',{'status':'completed','plan':plan,'elapsed_seconds':time.monotonic()-start,'scene_records':len(done),'grids':[8,14],'torch':torch.__version__,'numpy':np.__version__,'device':torch.cuda.get_device_name() if args.device=='cuda' else 'cpu','max_original8_relative_RMS':max(d['original8_max_relative_RMS'] for d in done)})
if __name__=='__main__':main()
