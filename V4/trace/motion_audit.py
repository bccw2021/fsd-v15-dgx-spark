"""Independent CPU replay of rectangle transport. Diagnostics only, never imported by the predictor.

python3 -B -m V4.trace.motion_audit [--check]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT/'runs'
OUT = RUNS/'v4-trace-20261214/motion_audit'
BASE = RUNS/'v3-reentry-20261214/anchor'
CONTROL = RUNS/'v4-control-20261214'
REGION = RUNS/'v4-region-20261214/region'
STABLE = RUNS/'v3-continuity-20261214/stable'
SOURCES = {}


def check(cond, reason):
    if not cond:
        raise ValueError(reason)


def pin(p):
    with p.open('rb') as f:
        h = hashlib.file_digest(f, 'sha256').hexdigest()
    SOURCES[str(p.relative_to(ROOT))] = h
    return h


def read(p):
    pin(p)
    return json.loads(p.read_text())


def array(p):
    pin(p)
    return np.load(p, allow_pickle=False)


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def intersection(a, b):
    return max(0., min(a[2],b[2])-max(a[0],b[0])) * max(0., min(a[3],b[3])-max(a[1],b[1]))


def overlap(a, b):
    ab = intersection(a,b)
    return ab / (intersection(a,a)+intersection(b,b)-ab)


def crop(box):
    x,y,r,b = map(round,box[:4])
    return np.s_[y:b,x:r]


def projection(proposal, cy, t):
    """Compute the rectangular prior independently of the Torch image warper."""
    path = proposal.get('path',proposal)
    x1,y1,x2,y2 = proposal['box'][:4]
    xc = path['centre_x'][t]
    scale = path['scale'][t]
    dy = path.get('vertical_px',[0.]*8)[t]
    w = (x2-x1)*scale
    projected = [max(0.,xc-.5*w), max(0.,(y1-cy)*scale+cy+dy),
                 min(448.,xc+.5*w), min(256.,(y2-cy)*scale+cy+dy)]
    # The model fades one pixel beyond the rectangle and avoids sampling its outer margin.
    u = (np.arange(448,dtype=np.float32)-np.float32(xc))/np.float32(scale)+np.float32((x1+x2)/2)
    v = (np.arange(256,dtype=np.float32)-np.float32(dy)-np.float32(cy))/np.float32(scale)+np.float32(cy)
    border = np.minimum(np.minimum(u-x1,x2-u)[None,:],np.minimum(v-y1,y2-v)[:,None])
    fade = max(3.,min(9.,.17*min(x2-x1,y2-y1)))
    weight = np.clip(np.minimum(np.minimum(u,831-u)[None,:],border+1)/fade,0.,1.)
    alpha = weight * weight * (3-2*weight) * ((u<=830)[None,:] & (v>=0)[:,None] & (v<=255)[:,None])
    return (projected if projected[0]<projected[2] and projected[1]<projected[3] else None),alpha,u,v


def cutoff_residual(source, draft, u, v, mask):
    """Use only the last observed image, so time-blended patches can have small nonzero error."""
    y,x = np.nonzero(mask)
    if not len(x):
        return dict(n=0,mae=None)
    i,j = u[x].astype(int), v[y].astype(int)
    tx,ty = (u[x]-i)[:,None], (v[y]-j)[:,None]
    a = source[j,i]*(1-tx) + source[j,i+1]*tx
    b = source[np.minimum(j+1,255),i]*(1-tx) + source[np.minimum(j+1,255),i+1]*tx
    return dict(n=len(x),mae=float(np.abs((1-ty)*a+ty*b-draft[y,x]).mean()))


def dynamic(retrieval, t, cy, source, draft, static_void):
    track = retrieval['tracking']
    props = track['proposals']
    layers = [*retrieval['arrivals'],*[props[i] for i in track.get('far_to_near_indices',[[]]*8)[t]]]
    trans = np.ones((256,448),np.float32)
    rows = []
    known = np.zeros_like(trans)
    opacity = {}
    for prop in reversed(layers):
        name = prop.get('id',prop.get('candidate'))
        box,alpha,u,v = projection(prop,cy,t)
        pixels = int((alpha>0).sum())
        if 'id' in prop:
            check(pixels==prop['pixels'][t], f'{name} t={t} mask pixels {pixels} vs {prop["pixels"][t]}')
        visible = trans*alpha
        opacity[name] = visible
        trans *= 1-alpha
        if 'id' in prop:
            known = np.maximum(known,visible*prop['strength'])
        if box is None:
            continue
        core = visible>.99
        rows.append(dict(track=name,kind='track' if 'id' in prop else 'arrival', projected=box,
                         weight_sum=float(visible.sum()),opaque_in_void=int((core&static_void).sum()),
                         opaque_rgb=cutoff_residual(source,draft,u,v,core)))
    return rows,known,opacity


def same_windows(anchor):
    """Prove the interaction between two separately reported acceptance rules."""
    stable = read(STABLE/'metrics.json')
    freeze = set(stable['keys'])-set(stable['active'])
    regular = set(anchor['groups']['original']['keys'])
    check(len(freeze)==40 and len(regular)==23 and regular<=freeze,'cohorts')
    v3 = {r['key']:r for r in anchor['windows']}
    old = {r['key']:r for r in stable['windows']}
    for k in sorted(freeze):
        x,y = [array(p/k/'rgb.npy') for p in (BASE,STABLE)]
        check(np.array_equal(x,y) and digest(x)==v3[k]['rgb_sha256']==old[k]['rgb_sha256'],k)
        check(v3[k]['truth_sha256']==old[k]['truth_sha256'],k+' label')
    return dict(regular=sorted(regular),protected=sorted(freeze),regular_protected=len(freeze&regular),
                confirmed_bit_identical=len(freeze),
                implication='Under identical labels, deterministic LPIPS protocol and averaging, preserving these '
                '40 outputs forces equality on all 23 regular windows. Strict reduction there and old '
                'pixel preservation cannot both pass.')


def evidence(k, base, scores, truth_boxes):
    b = BASE/k
    r = REGION/k
    a,j = read(b/'result.json'),read(r/'result.json')
    prior = a['trace']['shared']
    now = j['trace']['shared']
    ret = now['retrieval']
    check(ret=={f:v for f,v in prior['retrieval'].items() if f!='support'},k+' different tracks')
    check(prior['source_initial_sha']==now['source_initial_sha']==j['trace']['source_sha256'],k+' changed raw encoding')
    check(a['trace']['target_c2w_m']==j['target_c2w_m'],k+' pose')
    tracks = read(RUNS/'v3-continuity-20261214/ids'/(k+'.json'))
    with array(RUNS/'v2-camera-wide-20261213/wide'/(k+'.npz')) as p:
        wide,ids = p['rgb'],p['ids']
        check(ids.tolist()==tracks['frame_ids']==a['history'][-4:]==j['history'][-4:],k+' ids')
        check([digest(x) for x in wide]==tracks['images_sha256'],k+' sha history')
        check(digest(wide[-1])==a['wide_sha256']==j['wide_sha256'],k+' cutoff sha')
        cy = float(p['K'][1,2])
    draft = array(b/'draft.npy')
    check(digest(draft)==a['draft_sha256']==j['draft_sha256'],k+' unmatched draft')
    check(np.array_equal(draft[0],wide[-1,:,192:-192]),k+' wrong crop')
    with array(b/'masks.npz') as p:
        missing = p['void']
    alpha = array(b/'alpha.npy')
    gate = array(r/'gate8.npy')
    weights = array(b/'object_weight.npy') if ret['tracking']['proposals'] else np.zeros_like(alpha)
    data,area,opacity = zip(*(dynamic(ret,t,cy,wide[-1],draft[t+1],missing[t]) for t in range(8)))
    pixels = np.stack(area).reshape(2,4,32,8,56,8).mean((3,5)).max(1)
    discrepancy = float(np.max(np.abs(pixels-weights[:,0])))
    check(discrepancy<2e-5,k+f' mismatch in object-weight replay {discrepancy}')
    # All positions above depend only on the archived history and forecasts.
    # Reference images and frames are opened below exclusively for evaluation.
    truth = array(RUNS/'v2-joint-20261213/truth'/(k+'.npy'))
    check(digest(truth)==base['truth_sha256']==truth_boxes['digest'] and
          digest(truth[0])==a['input_sha256']==j['input_sha256'],k+' reference')
    images = dict(draft=draft,anchor=array(b/'rgb.npy'),region=array(r/'rgb.npy'))
    for name in ('anchor','region'):
        check(digest(images[name])==scores[name][k]['rgb_sha256'],k+name)
    def expand(x):
        return np.repeat(np.repeat(x[:,0],8,1),8,2)
    maps = {name:expand(z) for name,z in dict(anchor_alpha=alpha,region_gate=gate,track4=weights).items()}
    rows = []
    for t,detections in enumerate(truth_boxes['frames']):
        options = sorted(((overlap(d['xyxy'],m['projected']),i,m['track'])
                          for i,d in enumerate(detections) for m in data[t]),reverse=True)
        used = set()
        pairs = {}
        for iou,i,track in options:
            if i not in pairs and track not in used and iou>0:
                pairs[i]=track,iou
                used.add(track)
        for i,det in enumerate(detections):
            real = det['xyxy']
            s = crop(real)
            obj = None
            track,iou = pairs.get(i,(None,0.))
            if track:
                rect = next(p['projected'] for p in data[t] if p['track']==track)
                shift = ((np.array(rect)-np.array(real)).reshape(2,2).mean(0)).tolist()
                obj = dict(track=track,xyxy=rect,iou=iou,delta_px=shift,
                           coverage=float(opacity[t][track][s].mean()))
            hit = {}
            for name in ('anchor','region'):
                v=scores[name][k]
                pair=next((a for a in v['vehicle'][t]['pairs'] if a['real_index']==i),None)
                hit[name]=None if pair is None else dict(iou=pair['overlap'],xyxy=v['predictions'][t][pair['pred_index']]['xyxy'])
            label=truth[t+1][s].astype(np.float64)
            mae={name:float(np.abs(img[t+1][s]-label).mean()) for name,img in images.items()}
            rows.append(dict(t=t+1,idx=i,reference=real,transport=obj,static_void=float(missing[t][s].mean()),
                             controls={n:float(m[t//4][s].mean()) for n,m in maps.items()},matched=hit,mae=mae))
    active = [p['id'] for p in ret['tracking']['proposals']]
    arrivals = [p['candidate'] for p in ret['arrivals']]
    return dict(cutoff=int(ids[-1]),route=a['route'],verified_raw_wan_sha256=now['source_initial_sha'],
                verified_draft_sha256=j['draft_sha256'],max_weight_delta=discrepancy,history=tracks['tracks'],
                active=active,arrivals=arrivals,positions=data,labels=rows)


def audit():
    pin(Path(__file__).resolve())
    anchor=read(CONTROL/'anchor/score47.json')
    region=read(REGION/'score47.json')
    keys=anchor['groups']['large_right']['keys']
    check(len(keys)==5 and keys==region['groups']['large_right']['keys'],'fixed cohort')
    scores={n:{w['key']:w for w in s['windows']} for n,s in dict(anchor=anchor,region=region).items()}
    truth=read(RUNS/'v3-memory-20261213/vehicles/truth-boxes.json')['windows']
    protection=same_windows(anchor)
    windows={k:evidence(k,scores['anchor'][k],scores,truth[k]) for k in keys}
    rows=[row for w in windows.values() for row in w['labels']]
    check(len(rows)==115,'truth count')
    summary={}
    for t in (1,5,8):
        sub=[r for r in rows if r['t']>=t]
        aligned=[r for r in sub if r['transport'] and r['transport']['iou']>=.5]
        summary[str(t)]=dict(n=len(sub),transport_iou50=len(aligned),
                             anchor_hits=sum(bool(r['matched']['anchor']) for r in aligned),
                             region_hits=sum(bool(r['matched']['region']) for r in aligned),
                             aligned_missed_with_full_static_void=sum(not r['matched']['region'] and r['static_void']==1 for r in aligned))
    return dict(protocol='Post hoc only. Five fixed large right turns. Frames 1..8 at +0.1..0.8 s. '
                'Projected prior is the visible clipped rectangle, not a detected vehicle. Greedy one-to-one '
                'descending IoU with frozen YOLOv5s real boxes. Any positive overlap listed. IoU 0.50 for '
                'diagnostic counts. Reference rectangles rounded nearest integer for mean RGB absolute error '
                '(0..255), static background void fraction, own layer opacity, and 4-frame 8x8 coefficients. '
                'alpha is V3 source mixture, region_gate is V4 last velocity factor, not equivalent units. '
                'Opaque means post-occlusion layer opacity >0.99. Opaque error uses bilinear cutoff RGB '
                'without temporal blending as a separate diagnostic. History IDs, rectangles, and detections '
                'cannot prove identity, visibility or true motion. Labels never enter transport.',
                runtime=dict(python=platform.python_version(),numpy=np.__version__,device='CPU'),
                protection=protection,summary=summary,windows=windows,sources=SOURCES)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    report=audit()
    out=OUT/'summary.json'
    value=json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if args.check or out.exists():
        check(out.read_text()==value,'motion report changed')
    else:
        OUT.mkdir(exist_ok=True,parents=True)
        with out.open('x') as f:f.write(value)
    print(report['summary'])
