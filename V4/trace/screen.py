"""Diagnostics on intermediate lossless clips. Not an end-to-end replay."""
import argparse
from pathlib import Path
from V4.score import (pixels, prior, old, tracking, turn, REFERENCE, JOINT, ROOT,
                      measure_images, digest, read, write, sha)
RUN=ROOT/'runs/v4-trace-20261214'

def measure(name, scope, runtime, lp):
    replay,track=runtime
    track.cv2.setNumThreads(1)
    base,_=prior.controls(True)
    keys=set(read(ROOT/'runs/v4-control-20261214/anchor/score47.json')['groups'][scope]['keys'])
    rows=[]
    for w in base['windows']:
        k=w['key']
        if k not in keys:continue
        path=RUN/name/k/'rgb.npy'
        data=pixels(path)
        target=pixels(JOINT/'truth'/(k+'.npy'))
        assert digest(target)==w['truth_sha256']
        mask=turn.masks(REFERENCE/k,'anchor')
        stats=tracking(track.measure(data),w['request_deg'],w['flow']['real']['angles_deg'])
        rows.append(dict(key=k,route=w['route'],sha256=sha(path),stats=stats,
              images=measure_images(data,target,replay,lp)['mean'],
              outside=turn.regions({'trial':data},target,**mask)))
    images=old.paired(rows,lambda w:w['images'])['route_mean']
    angle=old.paired([w for w in rows if w['stats']],lambda w:w['stats'])['route_mean']
    missed=[w['key'] for w in rows if not w['stats']]
    zone=prior.zones(rows,'trial')
    print(name,scope,'SSIM LPIPS outside yaw',*(round(v,6) if v is not None else '-' for v in
          [images['ssim'],images['lpips'],zone['mae'],(angle or {}).get('tracking_mae_deg')]),'failed',missed,flush=True)
    return dict(name=name,scope=scope,images=images,missed=missed,angle=angle,zone=zone,rows=rows)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('scope',choices=['curves','large','original'])
    ap.add_argument('names',nargs='+')
    ap.add_argument('--check',action='store_true')
    opt=ap.parse_args()
    runtime=old.metrics()
    lp,ident=old.perceptual()
    for n in opt.names:
        r=measure(n,opt.scope,runtime,lp)
        write(RUN/n/('screen-'+opt.scope+'.json'),dict(**r,implementation=sha(Path(__file__)),lpips=ident),opt.check)
