"""Paired effects and diagnostics. This script reads saved predictions only."""
import argparse
from statistics import mean
import numpy as np
from V3.common import ROOT,read,sha,save
from V3.evaluate import JOINT
from V3.memory.paths import RUN as OLD
from V3.memory.verify import summarize,trip
from V3.memory.vehicle_score import EXAMPLE
from V3.revision.score import window, archive

RUN=ROOT/'runs/v3-visibility-20261214'
FULL=('bound','object','layers')
SMALL=('velocity','taper','texture','constant')


def frame_effects(arms,rows):
    result=[]
    for t in range(8):
        def metric(w,a):
            f=w['outside']['frames'][t]
            return f['metrics'][a]['mae'] if f['pixels'] else None
        result.append(dict(t=(t+1)/10,pixels=sum(r['outside']['frames'][t]['pixels'] for r in rows),
            windows=sum(r['outside']['frames'][t]['pixels']>0 for r in rows),
            arms={a:dict(lpips=trip(rows,lambda w:w['images'][a]['frames'][t]['lpips']),
                         ssim=trip(rows,lambda w:w['images'][a]['frames'][t]['ssim']),
                         outside=trip(rows,lambda w:metric(w,a))) for a in arms}))
    return result


def paired():
    records={k:read(RUN/k/'metrics.json') for k in FULL}
    cars={k:read((RUN if k in FULL else OLD)/'vehicles'/(k+'-scores.json')) for k in ('sensor','guard',*FULL)}
    base={r['key']:r for r in read(ROOT/'runs/v3-flashrender-20261213/replay/scores.json')['windows']}
    entries={k:{w['key']:w for w in d['windows']} for k,d in records.items()}
    master=entries['bound']
    seen,tracked,actions=[],{},{}
    for key,row in master.items():
        original=read(OLD/'guard'/key/'result.json')
        m={k:read(RUN/k/key/'result.json') for k in FULL}
        assert all(e[key]['request_deg']==row['request_deg'] for e in entries.values())
        assert all(z['trace']['noise_sha256']==original['trace']['noise_sha256'] for z in m.values())
        assert original['draft_sha256']==m['bound']['draft_sha256']
        assert m['object']['trace']['source_sha256']==m['layers']['trace']['source_sha256']
        assert m['object']['draft_sha256']==m['layers']['draft_sha256']
        if row['gate_applied']:
            seen.append(key)
            s=m['bound']['trace']['shared']['retrieval']['support']
            assert s['zero']>0 and s['total']==3584
        else:
            assert m['bound']['rgb_sha256']==original['rgb_sha256']
        for arm in ('object','layers'):
            control=entries[arm][key]
            for n in ('images','flow','stats','seconds'):
                row[n][arm]=control[n][arm]
            for f,g in zip(row['outside']['frames'],control['outside']['frames'],strict=True):
                assert f['pixels']==g['pixels']
                if f['pixels']:f['metrics'][arm]=g['metrics'][arm]
            if row['outside']['mean'] is not None:
                row['outside']['mean'][arm]=control['outside']['mean'][arm]
        src=m['object']['trace']['shared']['retrieval']['tracking']['proposals']
        layer=m['layers']['trace']['shared']['layer_updates']
        if src:
            tracked[key]=src
            assert src==m['layers']['trace']['shared']['retrieval']['tracking']['proposals']
            assert layer['calls']==12 and len(layer['changed'])==12
            assert layer['max_relative_rms']<=.11 and sum(layer['changed'])>0
            assert m['object']['trace']['prior_latent_sha']!=m['layers']['trace']['prior_latent_sha']
            assert sha(RUN/'object'/key/'object_weight.npy')==sha(RUN/'layers'/key/'object_weight.npy')
            actions[key]=layer
        else:
            assert not layer and len({v['rgb_sha256'] for v in m.values()})==1
    assert set(seen)==set(records['bound']['active'])
    assert len(master)==47 and len(seen)==7 and len(tracked)==3
    result=dict(active=seen,vehicles=tracked,layers=actions,groups={},
        unchanged_driving=len(master)*len(FULL),arm_checks={a:r['acceptance'] for a,r in records.items()})
    for g,group in cars['sensor']['groups'].items():
        rows=[master[k] for k in group['keys']]
        result['groups'][g]=summarize(rows,list(cars),cars,base,g)
        if g in ('curves','large_right'):result['groups'][g]['by_time']=frame_effects(cars,rows)
    result['hard']={a:v['example'] for a,v in cars.items()}
    result['breakdown']={a:r['stages_s'][a] for a,r in records.items()}
    return result


def ablations(keys):
    # Every intervention starts from identical past observations and a fresh diffusion run.
    prior=archive({})
    raw={r['key']:r for r in prior['windows']}
    from V3.evaluate import I
    jobs={j['key']:j for j in read(I/'gpu.json')}
    controls={}
    for arm in ('bound',*SMALL,'object','layers'):
        tiny=arm in SMALL
        if tiny:
            d=read(RUN/(arm+'-diagnostic.json'))
            assert set(d['keys'])==set(keys) and d['partial']
        scores=read(RUN/'vehicles'/(arm+('-partial' if tiny else '')+'-scores.json'))
        assert bool(scores['partial'])==tiny
        veh={r['key']:r for r in scores['windows']}
        controls[arm]=by_key={}
        for k in keys:
            path=RUN/arm/k
            info=read(path/'result.json')
            if tiny:
                row=window(path,arm,raw[k],prior['protocol']['K'],jobs[k])
                assert info['code']==d['code'] and info['tuning']==d['tuning']
                assert info['trace']['camera_hashes']==read(RUN/'object'/k/'result.json')['trace']['camera_hashes']
            else:
                row=next(w for w in read(RUN/arm/'metrics.json')['windows'] if w['key']==k)
            if arm in ('texture','constant','object'):
                assert info['trace']['prior_latent_sha']==read(RUN/'object'/k/'result.json')['trace']['prior_latent_sha']
            car=veh[k]['summary']
            by_key[k]=dict(lpips=row['images'][arm]['mean']['lpips'],ssim=row['images'][arm]['mean']['ssim'],
                           matches=car['matched'],real=car['real'],extra=car['extra'],mae=car['mae'],
                           elapsed=info['seconds']['total'],iou=scores['example']['8']['generated_best_iou'] if k=='curve-01' else None)
    return controls


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--primary-only',action='store_true')
    opt=parser.parse_args()
    data=paired()
    if not opt.primary_only:data['controls']=ablations(data['vehicles'])
    out=RUN/('primary.json' if opt.primary_only else 'summary.json')
    if opt.check or out.exists():assert data==read(out)
    else:save(out,data)
    for a,g in data['groups']['curves']['arms'].items():
        print(a,*[round(g[k],6) for k in ('lpips','ssim','outside','angle')],g['duration'])
