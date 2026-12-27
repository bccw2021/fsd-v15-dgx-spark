"""Compare fresh GPU observations and all driver fields to the unmodified implementation."""
from V3.common import digest,save,sha,stamp
import importlib
history=importlib.import_module("V4.stream.history")
from .worker import RUN

def run(model,name='uve'):
    import torch
    d=model.ctx.driver
    rows=[]
    t=stamp()
    history.slots(model)
    init=stamp()-t
    for key in ('tr2','curve-05','curve-07'):
        ref=None
        for mode in ['base','full','graph','ahead','graph','base']:
            stats={}
            pre=history.ahead(model,key) if mode=='ahead' else None
            with history.apply(model,'graph' if pre else mode,stats,pre):
                start=stamp()
                shot=d.predict(model.cases[key])
                sec=stamp()-start
                d.encoder.reset('turn-wide')
                wide=[d.encoder.step(x,float(t),'turn-wide',float(shot.K[0,0])) for x,t in zip(shot.history_wide_rgb,shot.history_times_s)]
            out=shot.driver.copy()
            out.pop('at')
            out.pop('shared')
            sig=dict(driver=out,features=digest(shot.history_feature),depth=digest(shot.history_depth_m),
                     wide=[(digest(x['features']),digest(x['depth_m'])) for x in wide])
            if ref is None:ref=sig
            same={k:sig[k]==ref[k] for k in sig}
            rows.append(dict(key=key,mode=mode,seconds=sec,same=same,stats=stats,
                             prefix=pre.receipt if pre else None))
            print('UVE',key,mode,round(sec,4),same,flush=True)
    save(RUN/(name+'.json'),dict(warm_s=init,rows=rows,history=sha(history.__file__),script=sha(__file__)))
