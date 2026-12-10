"""Summarize fixed comparisons and certify matching inputs without trusting rendered videos."""
import argparse, json
from statistics import mean, median
from pathlib import Path
from .decide import OUT, sha
from V2.atlas_views.audit import read
from .metrics import gate

TEST=['f0-pan_left','f1-pan_right','p110-pan_right','p244-pan_left']
NAMES={'both':'组合调整','aligned':'仅加特征对齐','adapted':'对齐＋定向训练'}
COMPARE=[('both','aligned'),('aligned','adapted'),('both','adapted')]
PATHS={key:key.split('-')[0]+' · '+('左摇' if key.endswith('left') else '右摇') for key in TEST}


def compare(flow,wide,old,new):
    def valid(k,region):
        x=wide[old]['all'][region]; y=wide[new]['all'][region]
        count='valid_frames' if k=='mae' else 'edge_valid_frames'
        if min(x[count],y[count])!=60:return None
        return y[k]<=x[k]
    candidate=flow[new] if old=='both' else flow[new]['paired_with'][old]
    tests=dict(gate(candidate,flow[old])['tests'])
    yaw=flow[new]['angles']
    angle=yaw['lk_apparent_total_deg']
    tests['angle']=None if angle is None else abs(angle-yaw['requested_total_deg'])<=3
    for region in ('new','overlap'):
        for metric in ('mae','edge_mae'):
            tests[region+'_'+metric]=valid(metric,region)
    return dict(tests=tests,passed=all(t is True for t in tests.values()),
                warp=[candidate['summary'][k] for k in ('baseline_common_warp_mae','common_warp_mae')])


def results():
    flow=read(OUT/'validation-flow.json');wide=read(OUT/'validation-wide.json')
    end=read(OUT/'validation-complete.json')
    trainer=read(OUT/'training/result.json');train=trainer['config']
    sources=read(OUT/'inputs/manifest.json')['rows']
    assert len({r['day'] for r in sources})==len({r['video_sha256'] for r in sources})==len({r['route'] for r in sources})==12
    assert not {s.split('-')[0] for s in train['order']} & {s.split('-')[0] for s in TEST}
    for p,h in train['files'].items():assert sha(Path(__file__).with_name(p))==h
    for p,h in trainer['checkpoints'].items():assert sha(OUT/'training'/p)==h
    assert sha(OUT/'ADAPT.md')==train['protocol']
    assert sha(OUT/'inputs/manifest.json')==train['source']
    for k,h in train['cache'].items():assert sha(OUT/'training/targets'/(k+'.pt'))==h
    log=read(OUT/'training/log.json')
    assert [r['key'] for r in log]==train['order'] and len(log)==24
    summary=dict(cases={},training=dict(params=train['params'],fit=trainer['fit_s'],prep=trainer['preparation_s'],
                 epoch_means=[mean(r['loss'] for r in log if r['epoch']==i) for i in (1,2)]))
    for key in TEST:
        observations={}
        for arm in NAMES:
            folder=OUT/key/arm
            assert sha(folder/'result.json')==end[key][arm]==flow[key][arm]['result_sha']==wide[key][arm]['result_sha']
            meta=read(folder/'result.json')
            assert meta['adapter']==(trainer['checkpoints']['step-24.pt'] if arm=='adapted' else None)
            f=flow[key][arm];w=wide[key][arm]
            record=dict(seconds=meta['seconds']['total'],theta=f['angles']['lk_apparent_total_deg'],
                target=f['angles']['requested_total_deg'],valid=f['angles']['valid_pairs'],
                grid=f['summary']['grid'],motion=f['summary']['motion_px'],coverage=f['summary']['coverage'],
                warp=f['summary']['common_warp_mae'],deform=f['summary']['lk_nonrigid_px'],
                new=w['all']['new']['mae'],edge=w['all']['new']['edge_mae'],
                overlap=w['all']['overlap']['mae'],overlap_edge=w['all']['overlap']['edge_mae'],
                tail=w['last8']['new']['mae'],early=w['first24']['new']['mae'],later=w['last36']['new']['mae'])
            observations[arm]=record
        comparisons={a+'-'+b:compare(flow[key],wide[key],a,b) for a,b in COMPARE}
        summary['cases'][key]=dict(samples=observations,tests=comparisons)
    summary['aggregate']={}
    for a in NAMES:
        rows=[v['samples'][a] for v in summary['cases'].values()]
        summary['aggregate'][a]={k:(median if k=='seconds' else mean)(r[k] for r in rows) for k in
            ('seconds','new','edge','overlap','overlap_edge','tail','early','later','grid','motion','coverage')}
    summary['passed']={a+'-'+b:sum(v['tests'][a+'-'+b]['passed'] for v in summary['cases'].values()) for a,b in COMPARE}
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    out=OUT/'assessment.json'
    data=results()
    if args.check:assert read(out)==data
    else:out.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(data['passed']);print(data['aggregate'])
