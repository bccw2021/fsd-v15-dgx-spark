"""Frozen single-worker Cruise with independent speed switches. No labels or earlier forecasts."""
from contextlib import ExitStack
from time import perf_counter
from unittest.mock import patch
import numpy as np
from V3.common import stamp,digest
from V4.region import predict as region
from V4.recover.predict import generate
from .history import apply as history_path, slots, ahead
from .draft import apply as draft_path
from .wan import apply as codec_path

# The existing model uses scoped bindings. One process handles one inference at a time.
def forecast(model,key,h='graph',d='sparse',w='fast',*,pre=None,emit=None):
    if h!='base':slots(model)
    receipt=dict(history={},draft={},wan={},modes=[h,d,w])
    if pre is not None:receipt['prior']=pre.receipt
    packets=[]
    def collect(start,batch):
        packets.append((start,perf_counter(),batch))
        if emit:emit(start,batch.copy())
    ticks=[]
    original=region.stamp
    def timestamp():
        t=original()
        ticks.append(t)
        return t
    start=stamp()
    with ExitStack() as stack:
        stack.enter_context(patch.object(region,'stamp',timestamp))
        stack.enter_context(history_path(model,h,receipt['history'],pre))
        stack.enter_context(draft_path(model,d,receipt['draft']))
        if w!='base':
            stack.enter_context(codec_path(model,w,receipt['wan'],collect))
        output=generate(model,'cruise',model.cases[key])
    m,driver,rgb,fields,masks,proposal=output
    assert len(ticks)==6 and m['key']==key and m['rgb_sha256']==digest(rgb)
    s=m['seconds']
    receipt['setup_s']=ticks[0]-start
    receipt['original_scope_s']=s['total']
    for name in ('observation_uve_drive','observed_pipeline','total'):
        s[name]+=receipt['setup_s']
    if w=='base':
        first=s['total']
        assert emit is None
    else:
        assert [i[0] for i in packets]==[1,5]
        assert np.array_equal(rgb[1:],np.concatenate([i[2] for i in packets]))
        assert ticks[4]<=packets[0][1]<=packets[1][1]<=ticks[5]
        first=packets[0][1]-start+s['detector_cpu']
        receipt['last_batch_s']=packets[1][1]-start+s['detector_cpu']
    s.update(first1=first,first4=first)
    assert first<=s['total']+1e-7
    m['stream']=receipt
    return output
