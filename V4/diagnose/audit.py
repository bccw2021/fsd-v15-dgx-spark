"""Cross-arm receipts, per-frame CSV, and geometry diagnostics. No inference."""
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np
from .geometry import RUN, ROOT, STAGES, read, digest, sha

ARMS = ('baseline','direct','flow','protect','surface','soft')


def fold(grid):
    uv = (grid+1)*np.array([224.,128.])-.5
    dy,dx = np.gradient(uv,axis=(1,2))
    return dx[...,0]*dy[...,1]-dy[...,0]*dx[...,1] <= 0


def case_study(arm, row):
    name='curve-15'
    assert row['key']==name and row['cutoff']==590
    result=read(RUN/arm/name/'result.json')
    boxes=read(ROOT/'runs/v3-memory-20261213/vehicles'/('cutoff-'+name+'.json'))
    assert result['wide_sha256']==boxes['digest']
    l,t,r,b=np.rint(boxes['boxes'][0][:4]).astype(int)
    l-=192
    r-=192
    with np.load(RUN/arm/name/'projection.npz') as p:
        depth=p['depth'][t:b,max(l,0):r]
        distance=float(p['pose'][-1,2,3])
        grid=p['grid']
        flips=fold(grid)
        if arm in ('surface','soft'):
            assert digest(grid)==result['intervention']['grid_sha256']
        metrics=dict(cutoff_box=[int(x) for x in (l,t,r,b)],depth_median_m=float(np.median(depth)),
                     longitudinal_m=distance,static_excluded=float((depth<=distance/.98).mean()),
                     outside_pixels=p['outside'].sum((1,2)).tolist(),fold_fraction=flips.mean((1,2)).tolist())
    series=[]
    for i,labels in enumerate(row['truth_boxes']):
        j=next(j for j,lbl in enumerate(labels) if lbl['xyxy'][0]<3 and lbl['xyxy'][2]>40)
        a,y,c,z=np.rint(labels[j]['xyxy']).astype(int)
        pix=(grid[i,y:z,a:c]+1)*[224.,128.]-.5
        hits=(pix[...,0]>=l)&(pix[...,0]<r)&(pix[...,1]>=t)&(pix[...,1]<b)
        obj=row['transitions'][i]['boxes'][j]
        series.append(dict(raw=590+2*(i+1),real_index=j,area=hits.size,hits=int(hits.sum()),
                           overlaps={s:obj[s]['best_iou'] for s in STAGES},pattern=obj['pattern']))
    return dict(metrics,series=series)


def verify(key,arm,rows):
    meta=read(RUN/arm/key/'result.json')
    before=read(RUN/'baseline'/key/'result.json')
    frozen=ROOT/'runs/v4-stream-20261221/fast'/key
    assert sha(frozen/'result.json')==meta['source_record']
    assert meta['cutoff']==max(meta['history']) and meta['seed']==17 and not meta['noncausal']
    for f in ['key','history','cutoff','steps','target_c2w_m','input_sha256','wide_sha256']:
        assert before[f]==meta[f]
    t=meta['trace']
    for f in ['noise_sha256','camera_hashes','clip_sha256','target_c2w_m']:
        assert before['trace'][f]==t[f]
    for f in ['depth_sha256','shared_sha256','feature_used','same_storage']:
        assert t['shared'][f]==before['trace']['shared'][f]
    assert t['shared']['same_storage'] and t['shared']['feature_used']==t['shared']['shared_sha256']
    driver=read(RUN/arm/key/'driver.json')
    ref=read(frozen/'driver.json')
    assert set(ref)==set(driver)
    assert all(driver[k]==ref[k] for k in driver if k not in ('at','shared'))
    assert driver['shared']['sha256']==ref['shared']['sha256']==t['shared']['shared_sha256']
    for file,expected in meta['code41'].items():
        folder=Path(__file__).parent
        if arm=='protect' and file=='experiment.py':
            folder=folder/'ablation'
        assert sha(folder/file)==expected,(arm,file)
    assert sha(RUN/arm/key/'result.json')==rows[key]['result_sha256']
    if arm=='direct':
        assert t['latent_sha256']==before['trace']['control']['base_latent']==t['control']['base_latent']
        assert t['source_sha256']==before['trace']['source_sha256']
        assert meta['wan_sha256']==before['wan_sha256']
    if arm=='protect':
        flow=read(RUN/'flow'/key/'result.json')
        assert all(meta[f]==flow[f] for f in ('draft_sha256','wan_sha256'))
        assert t['control']['base_latent']==flow['trace']['control']['base_latent']
        if meta['intervention']['applied']:
            assert meta['intervention']['prior_target_sha256']==flow['trace']['latent_sha256']
    if arm in ('flow','protect','surface','soft'):
        if not meta['intervention']['applied']:
            assert before['rgb_sha256']==meta['rgb_sha256']
        else:
            assert sha(RUN/'flow_inputs'/(key+'.npz'))==meta['intervention']['input_sha256']
            if arm in ('surface','soft'):
                assert sha(RUN/'road_inputs'/(key+'.npz'))==meta['intervention']['road_sha256']
    return meta


def arm_summary(arm,ref,writer):
    score=read(RUN/arm/'score.json')
    geo=read(RUN/arm/'geometry.json')
    rows={w['key']:w for w in score['windows']}
    assert len(rows)==47 and set(rows)==set(ref)==set(geo['windows'])
    trips=Counter()
    diff={}
    stages=('rgb',) if arm=='direct' else STAGES
    seconds=[]
    active=[]
    by_key={}
    for k,w in rows.items():
        m=verify(k,arm,rows)
        g=geo['windows'][k]
        assert w['truth_sha256']==ref[k]['truth_sha256']==g['truth_sha']
        assert w['truth_boxes']==ref[k]['truth_boxes']
        extra=m['intervention'].get('cpu_seconds',0.)
        sec=m['seconds']
        seconds.append([sec['first4']+extra,sec['total']+extra,sec['total'],extra,m['separate_decode_s']])
        if m['intervention'].get('applied'):
            active.append(k)
        for i,f in enumerate(g['frames']):
            assert f['raw_frame']==w['cutoff']+(i+1)*2
            for s in stages:
                t=w['stages'][s]
                v=t['vehicle'][i]
                a=t['images']['frames'][i]
                e=f[s]['road']
                writer.writerow([arm,k,w['route'],w['cutoff'],f['raw_frame'],(i+1)/10,
                                 f['alignment_ms'],s,v['real'],v['predicted'],v['matched'],
                                 v['predicted']-v['matched'],a['ssim'],a['lpips'],a['psnr_db'],
                                 e['edge_f1'],e['references'],e['matched'],e['success'],
                                 f['camera_xy_m'],f['camera_yaw_deg']])
        diff[k]=w['stages']['rgb']['vehicle'][7]['matched']-ref[k]['stages']['rgb']['vehicle'][7]['matched']
        trips[w['route']]+=diff[k]
        by_key[k]=dict(route=w['route'],end_delta=diff[k],forecast_s=seconds[-1][1])
    def counts(a):
        return dict(better=sum(v>0 for v in a),tied=sum(v==0 for v in a),worse=sum(v<0 for v in a))
    summary=dict(active=active,windows=counts(diff.values()),trips=counts(trips.values()),
                 by_key=by_key,delta_by_trip=dict(trips),groups={})
    summary['seconds_p50_p95']=dict(zip(('first4','full','no_extra_cpu','extra_cpu','diagnostic_decode'),
                          np.percentile(seconds,[50,95],axis=0).T.tolist(),strict=True))
    summary['warm_full_p50_p95']=np.percentile(np.asarray(seconds)[1:,1],[50,95]).tolist()
    summary['on_time']=sum(row[1]<=.8 for row in seconds)
    summary['checks']=score['gates']
    for group,data in score['groups'].items():
        summary['groups'][group]={}
        for s in stages:
            r=data['stages'][s]
            g=geo['groups'][group]
            a=r['angle']['common']
            def counts_at(x):
                return {f:x[f] for f in ('matched','real','extra','strict','precision','recall')}
            summary['groups'][group][s]=dict(images=r['images'],end=counts_at(r['end']),late=counts_at(r['late']),
                tracking=a['route_mean'],series=[v['vehicles']['matched'] for v in r['series']],
                road={t:{k:g[t][s]['road'][k] for k in ('edge_f1','motion_success','references','matched','success')}
                      for t in ('all','late','end')})
    if arm in ('baseline','surface','soft'):
        summary['curve15']=case_study(arm,rows['curve-15'])
    return summary


def main():
    fixed=read(RUN/'baseline'/'score.json')
    ref={w['key']:w for w in fixed['windows']}
    dates=sorted({w['route'].split('|')[1][:10] for w in ref.values()})
    assert len(dates)==19 and len({w['route'] for w in ref.values()})==24
    with (RUN/'frames.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('arm key route cut raw horizon_s offset_ms stage real predicted matched extra ssim lpips psnr_db road_f1 refs tracked within3px xy_m yaw_deg'.split())
        report={name:arm_summary(name,ref,writer) for name in ARMS}
    out=dict(dates=dates,arms=report)
    (RUN/'summary.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')
    print('6 × 47 driver, camera and source receipts verified.')
    print('47/47 unblended latent hashes matched the frozen pre-integration tensor.')
    for a,r in report.items():
        print(a,len(r['active']),r['windows'],r['trips'],r['seconds_p50_p95']['full'])


if __name__=='__main__':
    main()
