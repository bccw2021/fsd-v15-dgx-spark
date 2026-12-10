"""Apply the locked rule to the four original cases only."""
import json
from statistics import mean
from V2.atlas_views.inputs import ROOT, sha
from V2.atlas_views.report import CASES
OUT=ROOT/'runs/v2-atlas-factor-20261209'
def decide(data):
    if set(data)!=set(CASES):raise ValueError('need original four cases')
    order={}
    for arm in ('no_pan','outside','both'):
        num=sum(row[arm]['gate']['pass'] for row in data.values())
        static=mean(row[arm]['static_overlap']['mean'] for k,row in data.items() if 'pan_' in k)
        order[arm]=[-num,static,int(arm=='both')]
    return dict(choice=min(order,key=order.get),rank=order)
if __name__=='__main__':
    src=OUT/'metrics.json'
    ans=decide(json.loads(src.read_text()))
    ans.update(metrics=sha(src),plan=sha(OUT/'PLAN.md'))
    name=OUT/'choice.json'
    if name.exists():assert json.loads(name.read_text())==ans
    else:name.write_text(json.dumps(ans,indent=2)+'\n')
    print(ans['choice'])
