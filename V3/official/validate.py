"""Repeat all 27 frozen tests on the actual forecast. Only paths are relocated."""
import argparse,sys,json
from pathlib import Path
from unittest.mock import patch
from V3.reentry import score,identity,verify,verdict
from V3.evaluate import read,sha,require
U=score.RUN.parent/'v3-official-20261214'
F=U/'frozen'
OLD=score.RUN/'anchor'
def main(arm,full,check):
    assert arm.isalpha() and arm not in ('adapted','retake','real','high','native','still','draft','camera')
    partial=not full
    scope='47' if full else '7'
    files=read(U/(arm+'-'+scope+'.json'))
    assert len(files['keys'])==int(scope)
    for key,digest in files['records'].items():
        p=U/arm/key
        f=F/arm/key
        assert sha(p/'result.json')==digest
        assert read(p/'result.json')['frozen_sha']==sha(f/'result.json')
        assert sha(p/'rgb.npy')==sha(f/'rgb.npy')
    score.RUN=identity.RUN=verdict.RUN=F
    identity.OUT=F/'identity'
    sys.argv=['audit',arm]+(['--partial'] if partial else [])+(['--check'] if check else [])
    score.main()
    identity.main()
    # New GPU worker persists across runs. Verify each process-relative ID
    # against its own trace before comparing block-relative IDs across workers.
    def local_calls(path):
        data=read(path)
        path=Path(path)
        if path.name=='driver.json':
            seq=data['shared']
            pos=seq['call']
            assert pos>=16 and seq['calls']==list(range(pos-15,pos+1))
            assert seq['endpoint_calls']==seq['calls'][3::4]
            assert seq['endpoint_ids']==data['history_ids'][3::4]
            meta=read(path.with_name('result.json'))
            assert sha(path)==meta['driver_sha256']
            assert meta['trace']['shared']['call']==pos
            assert seq['sha256']==meta['trace']['shared']['shared_sha256']
            for field in ('calls','endpoint_calls'):
                seq[field]=[i-pos+16 for i in seq[field]]
        return data
    with patch.object(verify,'read',local_calls):
        verify.verify(arm,partial)
    def redirect(fn):
        def readfile(path):
            path=Path(path)
            base=U/'v3-occlusion-20261214'
            if path.is_relative_to(base):
                path=U.parent/'v3-occlusion-20261214'/path.relative_to(base)
            return fn(path)
        return readfile
    with patch.object(verdict,'read',redirect(read)),patch.object(verdict,'sha',redirect(sha)):
        v=verdict.evaluate(arm,partial)
    prev=read(OLD/('verdict.json' if full else 'diagnostic.json'))
    x=v['values'][arm]
    ref=prev['values']['anchor']
    a,b=[q['regions']['curves'] for q in (x,ref)]
    m=read(F/arm/('metrics.json' if full else 'partial.json'))
    prior=read(OLD/('metrics.json' if full else 'partial.json'))
    valid=[w['key'] for w in prior['windows'] if w['key'] in prior['groups']['curves']['keys'] and w['stats']['anchor']]
    rows=[w for w in m['windows'] if w['key'] in valid]
    coverage=len(rows)==len(valid) and all(w['stats'][arm] for w in rows)
    yaw=score.old.paired(rows,lambda w:w['stats'][arm])['route_mean']['tracking_mae_deg'] if coverage else None
    conditions=dict(lpips=a['images']['lpips']<b['images']['lpips'],ssim=a['images']['ssim']>=b['images']['ssim'],
                   late=a['late']['mae']<=b['late']['mae'],coverage=bool(coverage),
                   yaw=bool(coverage) and yaw<=ref['curves_common_angle']['tracking_mae_deg'],
                   t8=x['end']['matched']>=7,t8strict=v['vs_smooth']['end_strict']>=5,
                   rear=x['late']['matched']>=30,pairs=x['late_identity']['continuous_pairs']>=19)
    changed=[r['key'] for r in m['windows'] if r['rgb_sha256']!=read(OLD/r['key']/'result.json')['rgb_sha256']]
    assert set(changed)<=set(m['active'])
    result=dict(frozen=v,prior=sha(OLD/('verdict.json' if full else 'diagnostic.json')),vs_anchor=conditions,
                changed=changed,common=valid,yaw=yaw,passes=all(conditions.values()) and v['passes'] if full else None)
    dst=F/arm/('verdict.json' if full else 'diagnostic.json')
    text=json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if check or dst.exists():require(dst.read_text()==text,'changed verdict')
    else:dst.write_text(text)
    print('previous',v['passes'],[k for k,s in v['checks'].items() if not s])
    print('vs anchor',result['passes'],[k for k,s in conditions.items() if not s],a['images'],yaw)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm')
    p.add_argument('--full',action='store_true')
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    main(a.arm,a.full,a.check)
