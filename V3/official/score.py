"""CPU-only, post-generation measurements. Score raw lossless RGB against the fixed V3 records.
python3 -B -m V3.official.score ARM [ARM ...] [--full] [--check]
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import platform
import re
from statistics import mean

# Enforce the same single-device CPU environment before importing torch/NumPy.
from V3.continuity.score import e, old, turn, vis, cars, vehicle_detector, vehicle_labels, np
from V3.evaluate import sha, pixels, read, require
from V3.viewer import digest
from V3.reentry.verdict import zones

RUN = e.ROOT / "runs/v3-official-20261214"
PREV = e.ROOT / "runs/v3-reentry-20261214"
REFERENCE = PREV / "anchor"
TRUTH = vis.VEHICLES / "truth-boxes.json"
FROZEN = {
    REFERENCE / "metrics.json": "dee28999316cbe0fe071e45fb155cbff682c45217f668e3047794592e1be15da",
    REFERENCE / "partial.json": "b23df8d24f8f6b6702b73d001a52fd54c752590a06f646f9e9f882e3573070df",
    PREV / "vehicles/anchor-boxes.json": "43eddb87fef90bf0565c8d2e6399d3a9673d9edc3f35874c80e54864ddec6a0f",
    PREV / "vehicles/anchor-scores.json": "2ea91e333984e3d794ebb96e5bef0d96b521eb26ad13f54d70f8a30b37ab5b5c",
    TRUTH: vis.SEALED[TRUTH],
}


def controls(full):
    for path, h in FROZEN.items():
        require(sha(path)==h, f"changed reference {path}")
    base = read(REFERENCE / ("metrics.json" if full else "partial.json"))
    require(base["arm"]=="anchor" and base["partial"]!=full
            and len(base["windows"])==len(set(base["keys"]))==(47 if full else 7)
            and len(base["active"])==7, "reference scope")
    files = [e.REPLAY,e.JOINT/"track.py", *(Path(mod.__file__).resolve()
              for mod in (e, old, turn, cars, vehicle_detector, vehicle_labels))]
    hashes = {str(f.relative_to(e.ROOT)): sha(f) for f in files}
    for path,value in hashes.items():
        require(base["source_sha256"][path]==value, f"metric code drift {path}")
    hashes.update({str(p.relative_to(e.ROOT)):h for p,h in FROZEN.items()})
    for path in (Path(__file__).resolve(),e.ROOT/"V3/reentry/verdict.py"):
        hashes[str(path.relative_to(e.ROOT))]=sha(path)
    return base,hashes


def measure_images(clip,truth,replay,lp):
    images = replay.image_scores(clip,truth,lp)
    images['mean']['last_lpips']=images['frames'][-1]['lpips']
    # Independent full-frame arithmetic and raw brightness-difference diagnostic.
    for frame,a,b in zip(images['frames'],clip[1:],truth[1:],strict=True):
        d = a.astype(np.float64)-b
        require(abs(frame['mae']-float(abs(d).mean()))<1e-9,'MAE drift')
        mse = (d*d).mean()
        if mse>0:
            require(abs(frame['psnr_db']-10*np.log10(255**2/mse))<1.e-7,'PSNR drift')
    return images


def vehicle_summary(rows,start=0,end=8):
    frames=[f for row in rows for f in row['vehicle'][start:end]]
    pooled=cars.aggregate(frames)
    values={}
    for r,g in e.by_route(rows).items():
        recall=[]
        for row in g:
            scores=[q['matched']/q['real'] for q in row['vehicle'][start:end] if q['real']]
            if scores: recall.append(mean(scores))
        if recall: values[r]=mean(recall)
    return dict(pooled,route_mean=mean(values.values()) if values else None,
                by_route=values, strict=sum(p['overlap']>=.60 for f in frames for p in f['pairs']))


def group(rows):
    # Keep angle validity explicit even when an image comparison is available.
    paired=old.paired([w for w in rows if w['stats'] is not None],lambda w:w['stats'])
    a={k: None for k in ['tracking_mae_deg','last_gap_deg','observed_mae_deg','amplitude_deg','request_deg']}
    common=old.paired([w for w in rows if w['stats'] is not None and w['anchor_stats'] is not None],
                       lambda w:dict(trial=w['stats'],anchor=w['anchor_stats']))
    angle=dict(paired,**(paired['route_mean'] or a),
               lost=[w['key'] for w in rows if w['anchor_stats'] and not w['stats']],
               failed=[w['key'] for w in rows if not w['stats']], common=common)
    images=old.paired(rows,lambda w:w['images']['mean'])
    secs=[w['seconds']['total'] for w in rows]
    return dict(keys=images['valid_keys'],windows=len(rows),routes=images['valid_routes'],frames=len(rows)*8,
        images=images['route_mean'],by_route=images['by_route'],angle=angle,
        outside=zones(rows,'trial',start=0),late_outside=zones(rows,'trial'),
        void=zones(rows,'trial','void_metrics'),last_outside=zones(rows,'trial',start=7),
        all_frames=vehicle_summary(rows),late=vehicle_summary(rows,4),end=vehicle_summary(rows,7),
        latency_s=dict(old.timing(secs),within_horizon=sum(t<.8 for t in secs)),
        series=[dict(t_ds=i+1,images=old.paired(rows,lambda w:w['images']['frames'][i])['route_mean'],
                     outside=zones(rows,'trial',start=i,end=i+1),vehicles=vehicle_summary(rows,i,i+1)) for i in range(8)])


def evaluate(arm,full=False):
    require(re.fullmatch('[a-zA-Z][a-zA-Z_0-9-]*',arm),'invalid arm')
    base,code=controls(full)
    manifest=None
    if arm!='anchor':
        evidence=RUN/f'{arm}-{47 if full else 7}.json'
        manifest=read(evidence)
        require(manifest['arm']==arm and len(manifest['keys'])==len(base['keys']) and
                set(manifest['keys'])==set(manifest['records'])==set(base['keys']),'incomplete manifest')
        code[str(evidence.relative_to(e.ROOT))]=sha(evidence)
    root=REFERENCE if arm=='anchor' else RUN/arm
    keys=base['keys']
    require(all((root/k/f).is_file() for k in keys for f in ('result.json','rgb.npy')), f'{arm} predictions incomplete')
    replay,track=old.metrics()
    track.cv2.setNumThreads(1)
    env=dict(device='CPU',python=platform.python_version(),numpy=np.__version__,
             torch=replay.torch.__version__,opencv=track.cv2.__version__)
    lp,identity=old.perceptual()
    require(env==base['environment'] and identity==base['lpips'] and lp is not None,'CPU environment drift')
    frozen=read(TRUTH)
    detector=vehicle_detector.Detector(threads=2)
    require(dict(frozen['model'],threads=2)==detector.info and frozen['side']=='truth','detector drift')
    refboxes=read(PREV/'vehicles/anchor-boxes.json')['windows']
    anchors={w['key']:w for w in read(PREV/'vehicles/anchor-scores.json')['windows']}
    rows=[]
    stages=set()
    for w in base['windows']:
        k=w['key']
        folder=root/k
        path=folder/'result.json'
        meta=read(path)
        rgb=pixels(folder/'rgb.npy')
        require(meta['key']==k and digest(rgb)==meta['rgb_sha256'],f'{k} prediction mismatch')
        require(meta['seed']==17 and meta['input_sha256']==w['input_sha256'],f'{k} seed/input')
        if manifest is not None:
            require(meta['arm']==arm and sha(path)==manifest['records'][k] and meta['code']==manifest['code'],
                    f'{k} stale result')
            require(meta['target_c2w_m']==read(REFERENCE/k/'result.json')['trace']['target_c2w_m'],
                    f'{k} changed target')
            require(meta['noncausal']==(arm in {'real','retake','high','adapted'}),f'{k} unexpected future access')
            stages.add((meta['stage'],meta['noncausal']))
            if 'frozen_sha' in meta:
                f=RUN/'frozen'/arm/k/'result.json'
                require(sha(f)==meta['frozen_sha'] and read(f)['rgb_sha256']==meta['rgb_sha256'],
                        f'{k} frozen artifact drift')
        else:
            stages.add(('causal V3',False))
        for field in ('route','cutoff','input_sha256','request_deg'):
            if field in meta:
                require(meta[field]==w[field],f'{k} changed {field}')
        require(meta.get('cutoff_frame',w['cutoff'])==w['cutoff'],f'{k} cutoff mismatch')
        if 'target_c2w_m' in meta.get('trace',{}):
            require(meta['trace']['target_c2w_m']==read(REFERENCE/k/'result.json')['trace']['target_c2w_m'],
                    f'{k} target pose mismatch')
        require(sha(REFERENCE/k/'masks.npz')==base['files_sha256'][k]['masks.npz'],f'{k} changed mask')
        truth=pixels(e.JOINT/'truth'/(k+'.npy'))
        real=frozen['windows'][k]
        require(w['input_sha256']==digest(truth[0]) and w['truth_sha256']==digest(truth)==real['digest']
                and w['route']==real['route'] and len(real['frames'])==8, f'{k} unpaired target')
        images=measure_images(rgb,truth,replay,lp)
        flow=track.measure(rgb)
        stats=e.tracking(flow,w['request_deg'],w['flow']['real']['angles_deg'])
        masks=turn.masks(REFERENCE/k,'anchor')
        outside=turn.regions({'trial':rgb},truth,**masks)
        pred=[detector(f) for f in rgb[1:]]
        vehicle=[cars.frame(k,i,truth[i],rgb[i],real['frames'][i-1],pred[i-1],masks['outside'][i-1])
                 for i in range(1,9)]
        if arm=='anchor':
            require(w['rgb_sha256']==meta['rgb_sha256'] and meta['seconds']['total']==w['seconds']['anchor']
                    and images==w['images']['anchor'] and flow==w['flow']['anchor']
                    and stats==w['stats']['anchor'],f'{k} anchor drift')
            require(pred==refboxes[k]['frames'] and vehicle==anchors[k]['frames'],f'{k} vehicle drift')
            for new,orig in zip(outside['frames'],w['outside']['frames'],strict=True):
                for field in new:
                    expected=orig[field]['anchor'] if isinstance(orig[field],dict) else orig[field]
                    got=new[field]['trial'] if isinstance(new[field],dict) else new[field]
                    require(got==expected,f'{k} mask metric drift {field}')
        rows.append(dict(key=k,route=w['route'],cutoff=w['cutoff'],request_deg=w['request_deg'],
                    input_sha256=w['input_sha256'],truth_sha256=w['truth_sha256'],rgb_sha256=meta['rgb_sha256'],
                    result_sha256=sha(path),mask_sha256=base['files_sha256'][k]['masks.npz'],
                    images=images,flow=flow,stats=stats,anchor_stats=w['stats']['anchor'],
                    outside=outside,predictions=pred,vehicle=vehicle,seconds=meta['seconds']))
        if len(rows)%10==0 or len(rows)==len(keys): print(arm,len(rows),'/',len(keys),flush=True)
    require([w['key'] for w in rows]==keys,'incomplete output')
    groups={'all':group(rows)}
    for name,reference in base['groups'].items():
        subset=[w for w in rows if w['key'] in reference['keys']]
        if subset:groups[name]=group(subset)
    for name,g in groups.items():
        if arm=='anchor':
            orig=base if name=='all' else base['groups'][name]
            require(g['images']==orig['route_mean']['images']['anchor'] and
                    g['latency_s']==orig['latency_s']['anchor'] and
                    g['angle']['route_mean']==orig['motion']['individual']['anchor']['route_mean'],
                    f'{name} group drift')
    require(groups['large_right']['late']['real']==60 and groups['large_right']['end']['real']==14,'reference boxes')
    require(all(sha(root/w['key']/'result.json')==w['result_sha256'] and digest(pixels(root/w['key']/'rgb.npy'))==w['rgb_sha256']
                for w in rows),'predictions changed during scoring')
    require(len(stages)==1,'mixed inputs')
    stage,noncausal=stages.pop()
    timing=('End-to-end causal V3 replay, including stored CPU detector and association times' if stage=='causal V3'
            else 'Cached source clip through pipeline decode/PIL. Excludes source preparation, prior driving and any student draft.')
    return dict(arm=arm,stage=stage,noncausal=noncausal,timing_scope=timing,keys=keys,groups=groups,windows=rows,environment=env,lpips=identity,detector=detector.info,
                sources=code,protocol=dict(
                scope='7 large turns for diagnostics or 47 fixed development windows. Use lossless RGB at +0.1 through +0.8 s.',
                aggregation='Uniform valid frames within windows, then windows within trips and trips. Timing pooled per window in seconds.',
                units='PSNR dB, RGB MAE 0-255, signed gradient difference 0-255 levels/px, angles degrees, LPIPS and SSIM unitless.',
                yaw='Optical flow from frame zero onward. Reference is the anchor request. Common contains the same valid windows as anchor intersect trial.',
                masks='Use anchor masks, never recompute from trial outputs. Void means no support in anchor, not necessarily in the trial.',
                label='Frozen YOLOv5s boxes, score >=0.35, greedy one-to-one IoU >=0.5. Counts pooled by frame. Class-agnostic car, truck, bus.',
                validity='Only history-only inputs with matched target requests are forecasts. Input and timing scope must be audited independently.'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arms',nargs='+')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--full',action='store_true')
    args=parser.parse_args()
    for arm in args.arms:
        data=evaluate(arm,args.full)
        dest=RUN/arm/('score47.json' if args.full else 'score7.json')
        encoded=json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
        if args.check or dest.exists():
            require(dest.read_text()==encoded,'score changed '+str(dest))
        else:
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open('x') as f:f.write(encoded)
        for name in ('all','curves','large_right'):
            g=data['groups'][name]
            print(arm,name,g['images'],'angle',g['angle']['tracking_mae_deg'],g['angle']['valid_windows'],
                  'late MAE',g['late_outside']['mae'],'cars',g['late']['matched'],g['end']['matched'],'median',g['latency_s']['median'])
if __name__=='__main__':main()
