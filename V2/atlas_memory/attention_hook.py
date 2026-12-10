"""Read-only observation of one 61-frame condition call. No teacher or reference data."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from V2.atlas_views import detail
from . import route


@contextmanager
def capture(engine,folder):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    batches=[]
    old=detail._read
    if route._read is not old:
        raise RuntimeError('Unexpected _read binding')

    def inspect(reader,high,phase,h,progress,sign):
        assert high is engine.detail
        n=len(progress)
        ids=h['ids'][0].reshape(n,448,100)
        gate=h['gate'][0].reshape(n,448)
        weights=gate.new_zeros(n*448,100)
        def record(_module,args):
            _,_,_,w,pos=args
            weights[pos]=w.detach()
        hook=high.register_forward_pre_hook(record)
        try:
            features=old(reader,high,phase,h,progress,sign)
        finally:
            hook.remove()
        batches.append((ids.short().detach(),weights.reshape(n,448,100),gate.detach(),progress.detach()))
        return features

    with patch.object(detail,'_read',inspect),patch.object(route,'_read',inspect):
        yield
    if len(batches)!=8:
        raise RuntimeError(f'Expected one 61-frame shot, got {len(batches)} read batches')
    names=('ids','weights','pre_gate','progress')
    data={name:torch.cat([b[i] for b in batches]).cpu().numpy() for i,name in enumerate(names)}
    assert data['ids'].shape==(60,448,100)
    np.testing.assert_allclose(data['progress'],np.arange(1,61)/60,atol=2e-6)
    np.testing.assert_allclose(data['weights'].sum(2),(data['pre_gate']>0).astype('f'),atol=2e-6)
    assert np.all(data['weights'][data['ids']<0]==0)
    fp=folder/'trace.npz'
    if fp.exists():
        with np.load(fp,allow_pickle=False) as z:
            for k,v in data.items():np.testing.assert_array_equal(v,z[k])
    else:
        tmp=folder/'trace.tmp.npz'
        np.savez_compressed(tmp,**data)
        tmp.replace(fp)
