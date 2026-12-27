"""Post-hoc diagnostics. No learned models and no selection of prediction inputs."""
import argparse, hashlib, json
from pathlib import Path
from statistics import mean
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/v4-control-20261214'
ANCHOR=RUN.parent/'v3-reentry-20261214/anchor'
TRUTH=RUN.parent/'v2-joint-20261213/truth'
def read(p):return json.loads(p.read_text())
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def raw(path,h):
    x=np.load(path,allow_pickle=False)
    assert x.shape==(9,256,448,3) and x.dtype==np.uint8
    assert hashlib.sha256(x.tobytes()).hexdigest()==h
    return x

def check():
    index=read(RUN/'late-compare.json')
    group=index['groups']
    base=read(RUN/'anchor/score47.json')
    signals={}
    times={}
    arms=('anchor','zero','v4','late')
    for row in base['windows']:
        k=row['key']
        truth=raw(TRUTH/(k+'.npy'),row['truth_sha256'])
        clips={'truth':truth}
        times[k]={}
        for a in arms:
            root=(ANCHOR if a=='anchor' else RUN/a)/k
            rec=read(root/'result.json')
            assert row['input_sha256']==rec['input_sha256']
            clips[a]=raw(root/'rgb.npy',rec['rgb_sha256'])
            times[k][a]=rec['seconds']
        mask=ANCHOR/k/'masks.npz'
        assert sha(mask)==row['mask_sha256']
        with np.load(mask) as data:out,void=data['outside'],data['void']
        assert not (void & ~out).any()
        gate_path=RUN/'v4'/k/'gate.npy'
        assert sha(gate_path)==index['controls'][k]['v4']['gate_file_sha']
        gate=np.load(gate_path,allow_pickle=False).reshape(2,16,28)
        side=out.reshape(2,4,16,16,28,16).any(axis=(1,3,5))
        signal=dict(route=row['route'],total=gate.size,interior=int((~side).sum()),
            gate_inside=float(gate[~side].sum(dtype=np.float64)),
            gate_side=float(gate[side].sum(dtype=np.float64)),last_x_texture={},late_unsupported={},
            late_pixels=int(void[4:].sum()))
        for a,x in clips.items():
            # Channel-wise differences, avoiding unsigned wraparound.
            signal['last_x_texture'][a]=float(np.abs(np.diff(x[-1].astype(np.int16),axis=1)).mean())
            if signal['late_pixels']:
                signal['late_unsupported'][a]=float(abs(x[5:][void[4:]].astype(np.int16)-truth[5:][void[4:]]).mean())
        signals[k]=signal
    cohorts={}
    for label in ('all','original','curves','large_right'):
        keys=base['groups'][label]['keys']
        subset=[signals[k] for k in keys]
        n=sum(x['interior'] for x in subset)
        count=sum(x['total'] for x in subset)
        weights=lambda name:sum(x[name] for x in subset)
        subset_void=[x for x in subset if x['late_pixels']]
        cohorts[label]=dict(windows=len(keys),routes=group[label]['routes'],tokens=count,inside=n,
            gate_inside=weights('gate_inside')/n if n else None,gate_outside=weights('gate_side')/(count-n) if count>n else None,
            last_x_texture_window_mean={a:mean(x['last_x_texture'][a] for x in subset) for a in clips},
            late_pixels=weights('late_pixels'),late_windows=len(subset_void),
            late_void_pixel_mae={a:sum(x['late_unsupported'][a]*x['late_pixels'] for x in subset_void)/weights('late_pixels')
                                 for a in arms} if subset_void else None)
    schedule={a:{m:float(np.median([v[a][m] for v in times.values()])) for m in times[k][a]}
              for a in arms}
    return dict(source=sha(Path(__file__)),groups=cohorts,windows=signals,stage_medians_s=schedule,
        note='Exploratory. Target slots correspond to 4 frames by 16x16 pixels. Interior means no outside pixels in that slot. Gate weights are not probabilities. Horizontal absolute neighbor difference is in 0-255 levels per pixel, at +0.8 s, equal window weights. Late void RGB MAE pools pixels of +0.5 to +0.8 s. Uses V3 masks. No gate or scoring decision uses this report.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    obj=check()
    dest=RUN/'regions.json'
    body=json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    if args.check or dest.exists():assert dest.read_text()==body
    else:dest.write_text(body)
    print(obj['groups']['curves'])
    print(obj['groups']['large_right'])
    print(obj['stage_medians_s']['v4'])
