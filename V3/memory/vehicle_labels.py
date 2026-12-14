"""CPU-only vehicle pseudo-labels for TRAINING. No imports by the inference code."""
from __future__ import annotations
import argparse
import json
import numpy as np
from .vehicle_cutoff import OUT,RUN
from .vehicle_detector import Detector
from V3.evaluate import sha,read
from V3.viewer import digest

def region(boxes,h=256,w=448):
    out=np.zeros((h,w),bool)
    for box in boxes:
        x,y,r,b=box['xyxy']
        out[max(0,int(y)):min(h,int(np.ceil(b))),max(0,int(x)):min(w,int(np.ceil(r)))]=True
    return out

def write_metadata(path,obj,check=False):
    if check or path.exists():
        assert read(path)==obj, f'changed vehicle evidence {path}'
        return
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    a=parser.parse_args()
    model=Detector()
    rows=read(RUN/'data/index.json')
    assert len(rows)==32
    stats={}
    for row in rows:
        key=row['key']
        path=RUN/'data'/(key+'.npz')
        assert row['split']=='train' and sha(path)==row['sha256']
        with np.load(path,allow_pickle=False) as z:
            im=z['target']
            ids=z['target_ids']
            assert digest(im)==row['target_sha256'] and im.shape==(9,256,448,3)
            assert np.array_equal(row['anchor']+np.arange(0,17,2),ids)
        detections=[model(rgb) for rgb in im[1:]]
        mask=np.stack([region(boxes) for boxes in detections])
        dst=OUT/(key+'.npz')
        if a.check or dst.exists():
            with np.load(dst,allow_pickle=False) as z:
                assert z['mask'].dtype==bool and np.array_equal(z['mask'],mask)
        else:
            with dst.with_suffix('.tmp').open('xb') as f:
                np.savez_compressed(f,mask=mask)
            dst.with_suffix('.tmp').replace(dst)
        n=sum(map(len,detections)); nframes=sum(bool(d) for d in detections)
        stats[key]=dict(boxes=n,frames=nframes,pixels=int(mask.sum()),mask_sha256=digest(mask),
                       target_sha256=digest(im),sha256=sha(dst))
        write_metadata(OUT/(key+'.json'),dict(key=key,purpose='training loss only',model=model.info,
                       detections=detections,ids=ids[1:].tolist(),stats=stats[key]),a.check)
        print(key,n,nframes,int(mask.sum()),flush=True)
    total=dict(windows=sum(bool(s['boxes']) for s in stats.values()),
               **{k:sum(s[k] for s in stats.values()) for k in ('boxes','frames','pixels')})
    print(total)
    write_metadata(OUT/'train.json',dict(model=model.info,train=stats,total=total),a.check)

if __name__=='__main__':main()
