"""Supplement only. Keep the three earlier runs and their score hashes byte-identical."""
from pathlib import Path
import argparse,platform,json
import numpy as np
from V3.common import read,save,sha,digest
from V3 import evaluate as e
from V3.turn import score as turn
from V3.revision import score as old
from .paths import RUN,ARMS
from . import score as base
from .gate import CKPT,ROOT,LIMIT

def additional_controls(prev,keys):
    records,sealed=base.controls('focus',prev,keys)
    path=RUN/'focus'
    d=read(path/'metrics.json')
    table={w['key']:w for w in d['windows']}
    assert d['driver_matches_V3']==47 and table.keys()==keys
    records['focus']=(path,table,d['files_sha256'])
    sealed[str((path/'metrics.json').relative_to(e.ROOT))]=sha(path/'metrics.json')
    return records,sealed

def evaluate():
    arm='guard'
    root=RUN/arm
    files=base.snapshot(root)
    manifest_path=RUN/'guard-complete.json'
    manifest=read(manifest_path)
    expected=dict(sha256=sha(RUN/'fit/adapter.pt'),step=50,gate_sha=sha(CKPT))
    assert manifest['tuning']==expected and len(files)==47 and set(files)==set(manifest['keys'])
    assert all(sha(Path(__file__).parent/name)==h for name,h in manifest['code'].items())
    prev=old.archive(files)
    refs,sealed=additional_controls(prev,files.keys())
    mod,track=old.metrics()
    env=dict(device='CPU',python=platform.python_version(),numpy=np.__version__,torch=mod.torch.__version__,opencv=track.cv2.__version__)
    assert env==prev['environment'] and old.perceptual()[1]==prev['lpips']
    jobs={j['key']:j for j in read(e.I/'gpu.json')}
    rows=[]
    active=[]
    for w in prev['windows']:
        key=w['key']
        path=root/key
        d=read(path/'result.json')
        a=read(RUN/'focus'/key/'result.json')
        assert d['code']==manifest['code'] and d['tuning']==expected
        assert a['trace']['source_sha256']==d['trace']['source_sha256'] and a['draft_sha256']==d['draft_sha256']
        assert a['trace']['latent_sha256']==d['trace']['prior_latent_sha']
        assert a['masks_sha256']==d['masks_sha256']
        row=old.window(path,arm,w,prev['protocol']['K'],jobs[key])
        turn.extend_window(root,arm,row,refs)
        base.check_sources(root,arm,row)
        use=d['trace']['gate_applied']
        assert use==(abs(row['request_deg'][-1])>LIMIT)
        if use:
            active.append(key)
            assert digest(np.load(path/'condition.npy'))==d['trace']['condition_rgb_sha']
            gate=np.load(path/'alpha.npy')
            assert gate.shape==(2,1,32,56) and np.all((gate>=0)&(gate<=.97))
            assert abs(gate.mean()-d['trace']['mean_gate'])<1e-5
        else:assert a['rgb_sha256']==d['rgb_sha256']
        row['gate_applied']=use
        rows.append(row)
        print('guard',len(rows),key,use,flush=True)
    assert len(active)==7 and base.snapshot(root)==files
    assert all(sha(e.ROOT/name)==h for name,h in sealed.items())
    out=base.summary(rows,arm,refs)
    groups={g:base.summary([w for w in rows if w['key'] in prev['groups'][g]['keys']],arm,refs) for g in ('original','curves')}
    sources=(*old.SEALED,*(Path(m.__file__).resolve() for m in (base,e,old,turn)),Path(__file__).resolve(),manifest_path,CKPT)
    out.update(arm=arm,active=active,inference=manifest,arms=(arm,*old.CONTROLS,*refs),groups=groups,
        gates=old.gates(groups['curves'],arm),windows=rows,driver_matches_V3=len(rows),environment=env,
        lpips=prev['lpips'],files_sha256=files,protocol=read(RUN/'focus/metrics.json')['protocol'],
        source_sha256={**prev['source_sha256'],**sealed,**{str(p.relative_to(e.ROOT)):sha(p) for p in sources}})
    return out

def vehicles(check,redetect=False):
    from . import vehicle_score as vs,vehicle_replay as vr
    # Local process registry. A separate file avoids changing the sealed three-arm comparison.
    from unittest.mock import patch
    with patch.object(vs,'ARMS',(*vs.ARMS,'guard')),patch.object(vr,'ARMS',(*vr.ARMS,'guard')):
        ref=vr.get_record('truth',check)
        trial=vr.get_record('guard',check,redetect)
        vs.score('guard',ref,trial,check)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--vehicles',action='store_true')
    p.add_argument('--redetect',action='store_true')
    opt=p.parse_args()
    if opt.vehicles:vehicles(opt.check,opt.redetect)
    else:
        d=evaluate()
        path=RUN/'guard/metrics.json'
        if opt.check or path.exists():
            assert json.loads(json.dumps(d))==read(path)
        else:save(path,d)
        print(d['groups']['curves']['comparisons']['sensor']['checks'])
