"""Compare projections and their complete, separately rerun forecasts."""
from contextlib import nullcontext
from statistics import median
from pathlib import Path
from V3.common import read,save,stamp,digest,sha
from V4.trace.predict import forecast
from V4.trace.worker import RUN as REF
from .worker import RUN
from .linear import optimize

def run(model,kind='verify',*args):
    keys=args or ('tr2','curve-07')
    rows=[]
    for key in keys:
        if kind=='verify':order=['broadcast','transpose']
        else:order=['broadcast','original','broadcast','broadcast','original']
        baseline=read(REF/'adaptive'/key/'result.json')
        for idx,mode in enumerate(order):
            checks=[] if kind=='verify' else None
            with (optimize(model,mode,checks) if mode!='original' else nullcontext()):
                m,driver,rgb,*_=forecast(model,model.cases[key],'adaptive')
            row=dict(key=key,mode=mode,warmup=idx==0 and kind!='verify',seconds=m['seconds'],rgb=digest(rgb),
                   exact=m['rgb_sha256']==baseline['rgb_sha256'],latent=m['trace']['latent_sha256']==baseline['trace']['latent_sha256'])
            if checks is not None:
                assert len(checks)==m['steps']*30
                row.update(projections=[(i,int(n),float(z)) for i,n,z in checks],
                           differences=sum(int(n) for i,n,z in checks))
            rows.append(row)
            print('timing',key,mode,row['exact'],row['latent'],row.get('differences'),round(m['seconds']['flashrender'],3),flush=True)
    save(RUN/('linear-'+kind+'.json'),dict(rows=rows,code=sha(__file__),layer=sha(Path(__file__).with_name('linear.py'))))
