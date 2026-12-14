"""Inspect big turns with the same identity rules as the complete run, for diagnostics."""
import json,sys
from .identity_eval import RUN,PREV,TRUTH,boxes,review_paths,window,group,read

def turns(arm):
    root=PREV if arm=='object' else RUN
    suffix='' if (root/arm/'metrics.json').exists() else '-partial'
    scores=read(root/arm/('partial.json' if suffix else 'metrics.json'))
    preds=read(root/'vehicles'/f'{arm}{suffix}-boxes.json')['windows']
    cohort=read(PREV/'vehicles/object-scores.json')['groups']['large_right']['keys']
    reference=read(TRUTH)['windows']
    det,manual=[],[]
    for w in scores['windows']:
        k=w['key']
        if k not in cohort:continue
        truth,paths=review_paths(k)
        trial=boxes(preds[k])
        det.append(window(k,w['route'],boxes(reference[k]),trial,w['request_deg']))
        if paths:manual.append(window(k,w['route'],truth,trial,w['request_deg'],paths))
    assert {x['key'] for x in det}==set(cohort)
    result=dict(detector=group(det)['pooled'],reviewed=group(manual)['pooled'],
                examples=[dict(key=x['key'],name=t['name'],hits=t['edges'].count('continuous'),total=len(t['edges'])) for x in manual for t in x['tracks']])
    assert result['reviewed']['real_pairs']==28 and result['detector']['real_pairs']==81
    return result
if __name__=='__main__':
    print(json.dumps({a:turns(a) for a in sys.argv[1:]},ensure_ascii=False,indent=2))
