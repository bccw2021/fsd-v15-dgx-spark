"""Alternate two uncached requests per cutoff, then seal the complete prediction files."""
import os,tempfile
from pathlib import Path
import numpy as np
from V3.common import ROOT,read,save,sha,digest
from V3.drive import replay_cases
from V4.recover.predict import files
from .worker import RUN
from .engine import forecast,slots

ARMS={'base':('base','off','base'),'fast':('graph','sparse','fast')}

def sources():
    code=files('cruise')
    for name in ('PLAN.md','run.sh','worker.py','history.py','draft.py','wan.py','engine.py','measure.py'):
        p=Path(__file__).with_name(name)
        code[str(p.relative_to(ROOT))]=sha(p)
    return code

def record(model,row,arm,position,code):
    k=row['key']
    folder=RUN/arm/k
    assert not folder.exists()
    m,driver,rgb,fields,masks,draft=forecast(model,k,*ARMS[arm])
    assert m['cutoff']==row['anchor']==max(m['history']) and len(m['history'])==16
    assert digest(rgb)==m['rgb_sha256'] and digest(draft)==m['draft_sha256']
    assert m['stream']['history'].get('prefix_hits',0)==0
    m.update(arm=arm,route=row['route'],position=position,code=code)
    folder.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        dest=Path(tmp)/k
        dest.mkdir()
        save(dest/'driver.json',driver)
        np.save(dest/'rgb.npy',rgb)
        np.save(dest/'draft.npy',draft)
        np.savez_compressed(dest/'signals.npz',**fields)
        m.update(driver_sha256=sha(dest/'driver.json'),signals_sha256=sha(dest/'signals.npz'))
        save(dest/'result.json',m)
        os.rename(dest,folder)
    return m

def run(model):
    cases=replay_cases()
    keys=[r['key'] for r in cases]
    assert len(set(keys))==len(keys)==47 and not any((RUN/arm).exists() for arm in ARMS)
    code=sources()
    slots(model)
    warm=[]
    for arm in ARMS:
        m,*_=forecast(model,'tr2',*ARMS[arm])
        warm.append(dict(arm=arm,seconds=m['seconds'],digest=m['rgb_sha256']))
    assert warm[0]['digest']==warm[1]['digest']
    save(RUN/'warm.json',warm)
    for i,r in enumerate(cases):
        pair=[]
        for j,arm in enumerate(('base','fast') if i%2==0 else ('fast','base')):
            pair.append(record(model,r,arm,i*2+j,code))
        a,b=sorted(pair,key=lambda m:m['arm'])
        equal=[x for x in ('draft_sha256','rgb_sha256') if a[x]!=b[x]]
        print(i+1,r['key'],equal,round(a['seconds']['total'],4),round(b['seconds']['first4'],4),round(b['seconds']['total'],4),flush=True)
    assert sources()==code
    for arm in ARMS:
        save(RUN/(arm+'-47.json'),dict(arm=arm,keys=keys,records={k:sha(RUN/arm/k/'result.json') for k in keys},code=code))
