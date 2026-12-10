"""Independent CPU readback of the checkpoints, data split and angular supervision."""
from .assessment import OUT, read, sha, TEST
import torch
import numpy as np
from .align import LongResidual
from .wide_eval import checked_source, reference
from V2.atlas_views.geometry import path

def main():
    root=OUT/'training'
    result=read(root/'result.json');cfg=result['config']
    log=read(root/'log.json')
    assert len(log)==24 and all(r['grad']>0 and np.isfinite(r['loss']) for r in log)
    assert all(abs(r['loss']-.5*(r['seen']+r['new']))<1e-6 for r in log)
    assert set(cfg['order'][:12])==set(cfg['order'][12:])==set(cfg['cache'])
    for step in (12,24):
        fp=root/f'step-{step}.pt'
        assert sha(fp)==result['checkpoints'][fp.name]
        state=torch.load(fp,map_location='cpu',weights_only=True)
        assert state['config']==cfg and state['log']==log[:step] and state['step']==step
        m=LongResidual(6912)
        m.load_state_dict(state['adapter'],strict=True)
        assert all(torch.isfinite(p).all() for p in m.parameters())
        assert sum(p.numel() for p in m.parameters())==cfg['params']==124736
        opt=torch.optim.AdamW(m.parameters(),lr=cfg['lr'])
        opt.load_state_dict(state['optimizer'])
        assert len(opt.state)==4 and all(s['step'].item()==step for s in opt.state.values())
        print('checkpoint',step,'strict model + optimizer reload passed')
    records=read(OUT/'inputs/manifest.json')['rows']
    assert len(records)==12
    for key in ('route','day','video_sha256','history_sha256'):
        assert len({x[key] for x in records})==12
    assert not {s.split('-')[0] for s in TEST}&{k.split('-')[0] for k in cfg['order']}
    for key,h in cfg['cache'].items():
        f=root/'targets'/f'{key}.pt'
        assert sha(f)==h
        obj=torch.load(f,weights_only=True,map_location='cpu')
        src,traj=key.split('-')
        rgb,K,wide,_=checked_source(OUT,src)
        assert obj['source']==sha(OUT/'labels'/f'{key}.npz')
        poses=path(traj,61)
        with np.load(OUT/'labels'/f'{key}.npz') as labels:
            y=labels['y'];weights=labels['m']
            assert np.array_equal(y[0],rgb[-1])
            assert np.array_equal(obj['m'].numpy(),weights)
            assert np.allclose(weights.sum(0),weights.sum(0).astype(bool))
            # Independent warpPerspective versus remap. Check supported output only.
            max_mae=0.
            for i in [1,24,37,60]:
                target,masks=reference(wide,K,poses[i])
                ok=~masks['unknown']
                mae=np.abs(y[i].astype(float)-target)[ok].mean()
                assert mae<.02,(key,i,mae)
                max_mae=max(max_mae,mae)
                good=(weights[:,(i-1)//4].sum(0)>0).repeat(16,0).repeat(16,1)
                assert not (good&~ok).any()
            print(key,'max observed MAE',round(max_mae,7))
    print('PASS')
if __name__=='__main__':main()
