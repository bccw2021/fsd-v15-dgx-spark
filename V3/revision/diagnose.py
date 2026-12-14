"""Differential reshooting check with real video; expressly excluded from forecast scores."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from V3.evaluate import archived_module, JOINT, REPLAY, read, require
from .paths import RUN,KEYS,OLD
from V3.common import digest,sha

def run():
    track=archived_module(JOINT/'track.py')
    ev=archived_module(REPLAY)
    lp,ident=ev.metric_loader()
    rows=[]
    for key in KEYS:
        item={}
        ref=read(RUN/'references'/f'{key}.json')
        for angle in (0,-10,10):
            folder=RUN/'reshoot'/key/str(angle)
            meta=read(folder/'diagnostic.json')
            pred=np.load(folder/'render.npy')
            src=np.load(RUN/'references'/f'{key}_{angle}.npy')
            require(meta['noncausal'] and meta['seed']==17 and meta['rgb']==digest(pred) and
                    digest(src)==ref['sequence'][str(angle)] and meta['video']==ref['sequence']['0'] and
                    sha(folder.parents[4]/'V3/revision/diagnostic.py')==meta['code'],key)
            delta=np.linalg.inv(np.array(meta['source']))@np.array(meta['target'])
            np.testing.assert_allclose(np.rad2deg(np.arctan2(delta[:,0,2],delta[:,2,2])),np.linspace(0,angle,9),atol=1e-6)
            assert np.max(np.abs(delta[:,:3,3]))<1e-8
            if angle==0:
                noise=meta['noise']; z=meta['source_z']
            assert (noise,z)==(meta['noise'],meta['source_z'])
            for name,images in [('ref',src),('out',pred)]:
                Image.fromarray(images[-1]).save(folder/(name+'.png'))
            row=dict(key=key,delta=angle,truth=track.measure(src)['angles_deg'],output=track.measure(pred)['angles_deg'],
                noise_sha=noise,source_z=z,pred_sha=meta['rgb'],raw_sha=digest(src),
                quality=ev.image_scores(pred,src,lp)['mean'])
            item[angle]=row
            for name in ('truth','output'):
                seq=item[0][name]
                row[name+'_delta']=None if seq is None or row[name] is None else (np.array(row[name])-seq).tolist()
            rows.append(row)
        print(key,[(a,item[a]['output_delta'][-1] if item[a]['output_delta'] else None) for a in (-10,10)],flush=True)
    both=[r for r in rows if r['delta'] and r['output_delta'] and r['truth_delta']]
    summary=dict(expected=16,valid=len(both),same_direction=sum(r['output_delta'][-1]*r['delta']>0 for r in both),
                 n_clips=len({r['key'] for r in both}),lpips=ident,rows=rows)
    if both:
        for mode in ('truth_delta','output_delta'):
            vals=np.array([r[mode] for r in both])
            target=np.stack([np.linspace(0,r['delta'],9)[1:] for r in both])
            summary[mode]=dict(abs_angle_deg=float(abs(vals[:,-1]).mean()),mae_deg=float(abs(vals-target).mean()),
                               final_error_deg=float(abs(vals[:,-1]-target[:,-1]).mean()))
    return summary

if __name__=='__main__':
    data=run()
    (RUN/'diagnostic.json').write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    print({k:v for k,v in data.items() if k not in ('lpips','rows')})
