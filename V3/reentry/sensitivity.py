"""Route influence and partial reviews. Read outputs only, never imported by a renderer."""
from pathlib import Path
import argparse,json
from statistics import mean
from V3.occlusion.evidence import RUN as PREV,read,probe,sha
from .identity import RUN

def compare(arm):
    verdict=read(RUN/arm/'verdict.json')
    assert not verdict['partial'] and len(verdict['checks'])==27
    refs=verdict['values']
    groups={}
    for which,measure in [('end','recall'),('late','recall'),('late','mae'),('late','gradients')]:
        def values(name):
            data=refs[name]
            if measure=='recall':return data[which]['by_route']
            return {k:v[0 if measure=='mae' else 1] for k,v in data['regions']['large_right'][which]['by_route'].items()}
        a=values('daylight')
        b=values(arm)
        assert a.keys()==b.keys()
        groups[which+'_'+measure]=dict(samples=len(a),diff_by_route={k:b[k]-a[k] for k in a},
            delta_excluding={k:mean(b[j]-a[j] for j in a if j!=k) for k in a})
    # Check all visible partial detections separately from full auto metrics.
    review=read(PREV/'evidence/daylight.json')
    attempts={}
    for f in sorted((RUN/'vehicles').glob('*-partial-boxes.json')):
        name=f.name.split('-')[0]
        boxes=read(f)['windows']
        counts={k:[] for k in ('V','P','C')}
        for key,case in review['cases'].items():
            for row in case['late']:
                i=row['t_ds']
                matched=probe(row['boxes'],boxes[key]['frames'][i-1])
                for b in row['boxes']:
                    if b['track'] in matched:counts[b['state']].append([key,i,b['track']])
        report=read(RUN/name/'diagnostic.json')
        assert report['passes'] is None
        rec=report['values'][name]
        attempts[name]=dict(sample_only=True,review=counts,end=rec['end']['matched'],
          late=rec['late']['matched'],strict=report['vs_smooth']['end_strict'],
          continuity=rec['late_identity']['continuous_pairs'],
          right_mae=rec['regions']['large_right']['late']['mae'],
          right_edge=rec['regions']['large_right']['late']['gradients'],
          failed=[k for k,v in report['checks'].items() if not v],sha=sha(f))
    return dict(arm=arm,leave_one_route_out=groups,preview=attempts)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('arm')
    cli.add_argument('--check',action='store_true')
    a=cli.parse_args()
    code=json.dumps(compare(a.arm),indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    dest=RUN/a.arm/'sensitivity.json'
    if a.check or dest.exists():assert dest.read_text()==code
    else:dest.write_text(code)
