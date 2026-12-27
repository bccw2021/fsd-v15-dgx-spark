"""Development probes, before the locked, interleaved replay."""
from V3.common import read,save,sha,digest
from V4.recover.worker import RUN as BEFORE
from .worker import RUN
from .engine import forecast,ahead
from pathlib import Path
import numpy as np

def run(model,name,*opts):
    path=RUN/(name+'.json')
    assert not path.exists()
    configs={'native':('base','off','base'),'history':('graph','off','base'),
             'draft':('base','sparse','base'),'wan':('base','off','fast'),
             'grid':('graph','grid','fast'),'coarse':('graph','coarse','fast'),
             'fast':('graph','sparse','fast'),'ahead':('graph','sparse','fast')}
    main=('tr2','curve-05','curve-07')
    keys=main if name!='extension' else ('curve-04','curve-12','dv0')
    rows=[]
    for i,k in enumerate(keys):
        for opt in opts if i%2==0 else opts[::-1]:
            pre=ahead(model,k) if opt=='ahead' else None
            m,d,rgb,fields,masks,draft=forecast(model,k,*configs[opt],pre=pre)
            ref=BEFORE/'cruise'/k
            prev=read(ref/'result.json')
            flags={key:m[key]==prev[key] for key in ('input_sha256','wide_sha256','draft_sha256','rgb_sha256')}
            flags.update({key:m['trace'][key]==prev['trace'][key] for key in
                    ('source_sha256','latent_sha256','control','camera_hashes','target_c2w_m','regional_control')})
            with np.load(ref/'signals.npz') as z:
                flags['signals']=all(np.array_equal(z[n],x) for n,x in fields.items())
            driver=read(ref/'driver.json')
            flags['driver']=all(d[n]==driver[n] for n in d if n not in ('at','shared'))
            flags['feature']=d['shared']['sha256']==driver['shared']['sha256']
            s=m['seconds']
            print(k,opt,[a for a,b in flags.items() if not b],*[round(s[n],4) for n in ('observation_uve_drive','source','lookup_s','wan_decode','first4','total')],flush=True)
            rows.append(dict(key=k,mode=opt,seconds=s,stream=m['stream'],equal=flags))
    save(path,dict(rows=rows,code={f.name:sha(f) for f in Path(__file__).parent.glob('*.py') if f.name in
        ('history.py','draft.py','engine.py','trial.py','wan.py')}))
