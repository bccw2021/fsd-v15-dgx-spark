"""Measure observed reconstruction errors on the exact memory-source extrapolation mask."""
import argparse
import json
import numpy as np
from PIL import Image
from V3.evaluate import JOINT, pixels, require, read
from V3.viewer import digest
from .paths import RUN


def measure():
    rows = []
    metrics = {w['key']: w for w in read(RUN/'memory/metrics.json')['windows']}
    for r in read(RUN/'padding.json'):
        key = r['key']
        truth = pixels(JOINT/'truth'/(key+'.npy'))
        clip = pixels(RUN/'memory'/key/'rgb.npy')
        info = metrics[key]
        require(digest(truth)==info['truth_sha256'] and digest(clip)==info['rgb_sha256'], 'unpaired '+key)
        require(info['route']==r['route'] and np.allclose(info['request_deg'],r['request_deg']), 'pose '+key)
        folder = RUN/'padding'/key
        border = np.load(folder/'footprint.npz', allow_pickle=False)['border']
        require(border.dtype==bool and border.shape==clip[1:].shape[:3], 'mask '+key)
        require(np.allclose(border.mean((1,2)),r['any_border']), 'fraction '+key)
        require(np.array_equal(border[-1]*255, np.asarray(Image.open(folder/'outside.png'))), 'png '+key)
        error = np.abs(clip[1:].astype(np.int16)-truth[1:]).mean(-1)
        def meanerr(a,mask):
            return float(a[mask].mean()) if mask.any() else None
        rows.append(dict(key=key,route=r['route'],frames=[
            dict(t=(i+1)/10, outside=int(b.sum()), outside_fraction=float(b.mean()),
                 within_mae=meanerr(e,~b),outside_mae=meanerr(e,b))
            for i,(b,e) in enumerate(zip(border,error))]))
    require(len({r['key'] for r in rows})==24, 'coverage')
    return dict(description='Post hoc. Exact memory condition footprint. RGB MAE /255 versus actual recorded camera. '
                'Displacement, depth, occlusion and driving error are confounded. Not a visibility label.', rows=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=measure()
    path=RUN/'border.json'
    if args.check:
        require(result==read(path), 'summary changed')
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for row in result['rows']:
        if row['frames'][-1]['outside_fraction']>.05:
            print(row['key'], row['frames'][-1])
