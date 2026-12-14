"""Run V3 with observed inputs only. Evaluation is a separate host process."""
import argparse
import os
import platform
import re
import sys
import tempfile
from datetime import datetime, timezone

import numpy as np
import torch

from .common import V, RUN, ROOT, digest, read, save, sha, stamp
from .drive import Drive, replay_cases
from .flash import Renderer

SEED = 17
CONTROLS = ('curve-04','curve-01')


def inference_code():
    files = [V/name for name in ('bridge.py','codec.py','common.py','drive.py','flash.py','kernel.py',
                                 'replay.py','run.sh','weights.json','vendor/upstream.json')]
    return {str(p.relative_to(ROOT)):sha(p) for p in files}


def prior_case(path, row, code, variant):
    meta = read(path/'result.json')
    for field in ('key','source','route'):
        assert meta[field]==row[field], field
    assert meta['trace']['variant']==variant and meta['seed']==SEED and meta['code']==code
    assert sha(path/'driver.json')==meta['driver_sha256']
    for f in ('input','rgb'):
        assert digest(np.load(path/(f+'.npy'),allow_pickle=False))==meta[f+'_sha256']
    return meta


@torch.no_grad()
def run_case(path, driver, engine, row, code, variant):
    if path.exists():
        return prior_case(path,row,code,variant)
    key = row['key']
    start = stamp()
    shot = driver.predict(row['source'],seed=SEED)
    middle = stamp()
    if shot.driver['key']!=key or shot.driver['cutoff_frame']!=row['anchor']:
        raise ValueError('mismatched observation')
    rgb, trace, seconds = engine.render(shot,seed=SEED,variant=variant)
    end = stamp()
    seconds.update(observation_uve_drive=middle-start, renderer=end-middle, total=end-start)
    if rgb.shape!=(9,256,448,3) or rgb.dtype!=np.uint8:
        raise ValueError('expected 1+8 lossless frames')
    if {'miniworld','V2.model','V2.atlas_views.runtime'} & sys.modules.keys():
        raise RuntimeError('V2 video unexpectedly loaded')
    path.parent.mkdir(parents=True,exist_ok=True)
    # Publish only complete folders. No scoring, evaluation labels or I outputs on this path.
    with tempfile.TemporaryDirectory(dir=path.parent,prefix='.staging-') as tmp:
        folder = type(path)(tmp)/'case'
        folder.mkdir()
        np.save(folder/'rgb.npy',rgb)
        np.save(folder/'input.npy',shot.rgb)
        np.save(folder/'K.npy',shot.K)
        save(folder/'driver.json',shot.driver)
        meta = dict(key=key,seed=SEED,source=row['source'],route=row['route'],history=shot.driver['history_ids'],
                    input_sha256=digest(shot.rgb),wide_sha256=digest(shot.wide_rgb),rgb_sha256=digest(rgb),
                    driver_sha256=sha(folder/'driver.json'),seconds=seconds,trace=trace,code=code,
                    projection=engine.identity['projection_sha256'],miniworld_loaded=False)
        save(folder/'result.json',meta)
        os.rename(folder,path)
    print(key,variant,'drive %.3f, model %.3f, total %.3f s'%(middle-start,end-middle,end-start),
          meta['rgb_sha256'][:12],flush=True)
    return meta


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--keys',nargs='+',help='subset of the 47, e.g. tr2 ts1 curve-04 curve-01')
    parser.add_argument('--tag',default='replay',help='output directory name, under the V3 experiment')
    parser.add_argument('--controls',action='store_true',help='also render the fixed paired interventions')
    args=parser.parse_args()
    if not re.fullmatch(r'(?:replay|rerun-[A-Za-z0-9_-]+)',args.tag):
        parser.error('use replay or rerun-<name>')
    rows = {r['key']:r for r in replay_cases()}
    order = list(dict.fromkeys(['tr2','ts1',*CONTROLS,*rows]))
    keys = args.keys or order
    if len(rows)!=47 or len(set(keys))!=len(keys) or not set(keys)<=rows.keys():
        parser.error('keys must be unique and present in the replay split')
    if args.controls and not set(CONTROLS)<=set(keys):
        parser.error('controls require both curve-04 and curve-01')
    root = RUN/args.tag
    other = RUN/(args.tag+'-controls')
    code = inference_code()
    torch.manual_seed(SEED)
    begin = stamp()
    driver = Drive()
    engine = Renderer()
    identity = dict(code=code,engine=engine.identity,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                    python=platform.python_version(),cuda=torch.version.cuda,encoder=driver.encoder.signature(),
                    driver=driver.driver.identity,calibration=driver.driver.calibration_sha256)
    info = root/'model.json'
    if info.exists():
        if read(info)!=identity:
            raise RuntimeError('replay inputs changed, use --tag rerun-<name>')
    else:
        save(info,identity)
    loaded = stamp()
    print('model ready',engine.identity['parameters'],'parameters in DiT',round(loaded-begin,2),'s')
    # Warm up on the same real cutoff and repeat once after driver reset.
    cold=run_case(other/'warmup',driver,engine,rows[keys[0]],code,'main')
    for key in keys:
        main_result=run_case(root/key,driver,engine,rows[key],code,'main')
        if key==keys[0]:
            print('warmup identical RGB:',cold['rgb_sha256']==main_result['rgb_sha256'])
    if args.controls:
        for key in CONTROLS:
            for v in ('without_feature','geometry_only','reverse_yaw'):
                run_case(other/v/key,driver,engine,rows[key],code,v)
    save(other/('timing-'+str(os.getpid())+'-'+str(len(keys))+'.json'),
         dict(at=datetime.now(timezone.utc).isoformat(),load_s=loaded-begin,wall_s=stamp()-begin,
              peak_allocated_bytes=torch.cuda.max_memory_allocated(),keys=keys,controls=args.controls))
    print('saved',root,len(keys),'windows',flush=True)


if __name__=='__main__':
    main()
