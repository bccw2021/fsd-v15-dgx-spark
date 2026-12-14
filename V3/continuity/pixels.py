"""Recompute per-frame RGB errors without the primary scoring code or OpenCV."""
import json,math,sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]/'runs'
RUN=ROOT/'v3-continuity-20261214'
PREV=ROOT/'v3-visibility-20261214'

def check(arm):
    data=json.loads((RUN/arm/'metrics.json').read_text())
    assert data['arm']==arm and data['driver_matches_V3']==47 and not data['partial']
    count=outside=0
    error=[0.,0.,0.]
    for w in data['windows']:
        k=w['key']
        p=RUN/arm/k
        truth=np.load(ROOT/'v2-joint-20261213'/'truth'/(k+'.npy'),allow_pickle=False)
        rgb=np.load(p/'rgb.npy',allow_pickle=False)
        assert np.array_equal(truth[0],np.load(p/'input.npy'))
        assert truth.shape==rgb.shape==(9,256,448,3) and truth.dtype==rgb.dtype==np.uint8
        with np.load(PREV/'object'/k/'masks.npz') as base,np.load(p/'masks.npz') as new:
            mask=base['outside']
            for n in ('outside','void','retrieved','current'):
                assert np.array_equal(base[n],new[n])
        for t,(d,on) in enumerate(zip(rgb[1:].astype('float64')-truth[1:],mask,strict=True)):
            scores=w['images'][arm]['frames'][t]
            ref=w['outside']['frames'][t]
            assert int(on.sum())==ref['pixels']
            count+=1
            mae=np.abs(d).mean()
            psnr=10*math.log10(255**2/np.square(d).mean())
            error[0]=max(error[0],abs(mae-scores['mae']))
            error[1]=max(error[1],abs(psnr-scores['psnr_db']))
            if on.any():
                outside+=1
                pixel=np.abs(d[on]).mean()
                error[2]=max(error[2],abs(pixel-ref['metrics'][arm]['mae']))
    print(arm,'frames',count,'with outside pixels',outside,'max abs deltas (MAE, PSNR, outside MAE)',error)
    assert count==376 and outside>0 and max(error)<1.e-5

if __name__=='__main__':
    for a in sys.argv[1:]:check(a)
