"""CPU reliability of one historical vehicle match. No look-ahead at inference.

Training uses only the 32 previously isolated training windows. YOLO boxes and
RGB edges are weak supervision. A matched box is not an identity annotation,
and apparent image velocity is not the physical speed of another vehicle.
"""
from collections import Counter
from pathlib import Path
import platform

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from V3.common import ROOT, digest, read, save, sha
from V3.memory.paths import RUN as TRAIN
from V3.memory.motion import extrapolate, shift_patch

OUT = ROOT/'runs/v3-visibility-20261214/trackfit'
CKPT = OUT/'track.pt'
FEATURES = ['detector', 'log_size', 'match_cost', 'roundtrip', 'displacement_per_box',
            'residual_deg_s', 'ego_mps']
EPOCHS = 100
LR = .035
L2 = .01


def features(box, motion, speed_mps, dt):
    """All inputs end at the cutoff. Absolute displacements are mirror invariant."""
    l, t, r, b, conf = box
    dx, dy = motion['dx'], motion['dy']
    rate, cost = motion['deg_s'], motion['cost']
    fx, fy = motion['fb_error']
    if not (0 <= l < r <= 832 and 0 <= t < b <= 256 and 0 <= conf <= 1 and
            .065 <= dt <= .135 and 0 <= speed_mps <= 70 and 0 <= cost <= .095 and
            max(abs(fx), abs(fy)) <= 2 and abs(rate) <= 32 and
            np.isfinite([dx, dy, fx, fy]).all()):
        raise ValueError('Invalid historical vehicle track')
    w, h = r-l, b-t
    return np.clip([(conf-.7)/.2, np.log2(np.sqrt(w*h)/64), (cost-.05)/.04,
                    np.hypot(fx, fy)/2, np.hypot(dx/w, dy/h)*.1/dt,
                    abs(rate)/16, speed_mps/8], -2, 2).tolist()


@torch.inference_mode()
def score(net, box, motion, speed_mps, dt):
    if motion is None:
        return 0.
    x = torch.tensor(features(box, motion, float(speed_mps), float(dt)), dtype=torch.float32, device='cpu')
    return float(net(x).sigmoid().item())


def restore():
    summary = read(OUT/'summary.json')
    if sha(CKPT) != summary['sha256'] or sha(Path(__file__)) != summary['config']['code']:
        raise ValueError('Track checkpoint or implementation changed')
    state = torch.load(CKPT, map_location='cpu', weights_only=True)
    assert state['config'] == summary['config'] and state['epoch'] == state['step'] == EPOCHS
    with torch.random.fork_rng(devices=[]):
        model = nn.Linear(len(FEATURES), 1, device='cpu')
    model.load_state_dict(state['model'])
    return model.eval().requires_grad_(False)


def match(wide, box, k, yaw, dt):
    """Same bidirectional strip as motion.track, including small rates for fitting."""
    l, t, r, b, conf = box
    if b-t < 16 or r-l < 20 or conf < .5:
        return None
    fx, cx = k[0, 0], k[0, 2]+192
    x = round(l+2) if l > cx else round(r-17)
    y, h = round(t+.1*(b-t)), max(10, round(.8*(b-t)))
    if x < 0 or x+15 > 832 or y < 0 or y+h > 256:
        return None
    a = np.arctan((x+7-cx)/fx)
    expected = fx*(np.tan(a+np.deg2rad(yaw))-np.tan(a))
    m = shift_patch(wide[-1], wide[-2], x, y, 15, h, expected)
    if not m:
        return None
    dx, dy, cost = m
    rev = shift_patch(wide[-2], wide[-1], x+dx, y+dy, 15, h, -expected)
    if not rev or abs(rev[0]+dx) > 2 or abs(rev[1]+dy) > 2:
        return None
    rate = np.rad2deg((np.deg2rad(yaw)+a-np.arctan((x+7+dx-cx)/fx))/dt)
    if abs(rate) <= 32:
        return dict(dx=dx, dy=dy, cost=cost, fb_error=[rev[0]+dx, rev[1]+dy], deg_s=float(rate))


def project(box, motion, k, yaw_deg):
    """For label assignment only, project the measured, possibly clipped extent."""
    fx, cx, cy = k[0, 0], k[0, 2], k[1, 2]
    u = (box[0]+box[2])/2
    centre = np.arctan((u-cx-192)/fx)
    omega, t = np.deg2rad(motion['deg_s']), np.arange(1, 9)/10.
    a = centre + .5*(omega*t + extrapolate(omega, t)) - np.deg2rad(yaw_deg)
    x = cx + fx*np.tan(a)
    scale = np.clip(np.cos(centre)/np.cos(a), .75, 1.3)
    offset = np.array([u, cy, u, cy])
    frames = {}
    for i, (c, s) in enumerate(zip(x, scale, strict=True)):
        z = np.array([c, cy, c, cy])
        visible = np.clip((box[:4]-offset)*s+z, 0, [448, 256, 448, 256])
        if (visible[2:]-visible[:2]).min() >= 8:
            frames[i] = (visible, (visible-z)/s+offset)
    return frames


def contour(rgb, box):
    # Coarse unsigned RGB gradients tolerate small detector offsets.
    l, t, r, b = box
    v = (torch.arange(24)+.5)/24
    y, x = torch.meshgrid((t+v*(b-t))/rgb.size(1), (l+v*(r-l))/rgb.size(2), indexing='ij')
    crop = F.grid_sample(rgb[None], 2*torch.stack([x, y], -1)[None]-1, align_corners=False)
    edges = crop.diff(dim=2).abs()[..., :23] + crop.diff(dim=3).abs()[:, :, :23]
    return F.avg_pool2d(edges.mean(1, keepdim=True), 4, 4, ceil_mode=True).flatten()


def labels(tracks, cutoff, target, boxes, times):
    """One-to-one per frame. Missing detections lower support, never imply zero speed."""
    previous = {}
    for i, detections in enumerate(boxes):
        candidates = []
        for j, tr in enumerate(tracks):
            if i not in tr['frames']:
                continue
            pred, _ = tr['frames'][i]
            tr['position'].append(0.)
            for h, det in enumerate(detections):
                obs = np.array(det['xyxy'])
                inter = np.maximum(0, np.minimum(pred[2:], obs[2:])-np.maximum(pred[:2], obs[:2])).prod()
                dice = 2*inter/((pred[2:]-pred[:2]).prod()+(obs[2:]-obs[:2]).prod())
                if dice >= .25:
                    candidates.append((float(dice), j, h))
        used, now = set(), {}
        for dice, j, h in sorted(candidates, reverse=True):
            if h in used or j in now:
                continue
            tr = tracks[j]
            pred, src = tr['frames'][i]
            obs = np.array(detections[h]['xyxy'])
            tr['position'][-1] = dice
            a, b = contour(cutoff, src), contour(target[i], obs)
            tr['contour'].append(float(2*a.dot(b)/(a.dot(a)+b.dot(b)+1e-8)))
            # Difference between projected and detected image velocities in box lengths/s.
            err = ((obs[:2]+obs[2:])-(pred[:2]+pred[2:]))*.5
            if j in previous:
                velocity = (err-previous[j])/(times[i]-times[i-1])
                normalized = velocity/(pred[2:]-pred[:2])
                tr['velocity'].append(float(1/(1+np.square(normalized/2.5).sum())))
            used.add(h)
            now[j] = err
        previous = now
    for tr in tracks:
        tr['visible'] = list(tr.pop('frames'))
        # Require spatial support for texture reuse. A single match has no velocity target.
        p = np.mean(tr['position'])
        terms = [p, np.mean(tr['contour']) if tr['contour'] else 0.]
        if tr['velocity']:
            terms.append(np.mean(tr['velocity']))
        tr['target'] = float(np.mean(terms))


@torch.no_grad()
def training_data():
    from V3.revision.memory import _registration
    data, vehicles = TRAIN/'data', TRAIN/'vehicles'
    rows, requests = read(data/'index.json'), read(data/'requests.json')
    assert len(rows) == len(requests) == 32
    train = read(vehicles/'train.json')['train']
    assert set(requests) == {r['key'] for r in rows} == set(train)
    items, windows = [], []
    for row in rows:
        key = row['key']
        req = requests[key]
        assert req['split'] == row['split'] == 'train' and req['route'] == row['route']
        path = data/(key+'.npz')
        cut, future = vehicles/('cutoff-'+key+'.json'), vehicles/(key+'.json')
        assert sha(path) == row['sha256'] == req['wide_sha256']
        obs = read(cut)
        with np.load(path, allow_pickle=False) as packet:
            wide, k, times = packet['wide'], packet['K'], packet['times']
            assert obs['key'] == key and obs['cutoff_only'] and obs['digest'] == digest(wide[-1])
            assert obs['array'] == 'wide[-1]' and obs['model']['threshold'] == .35
            assert obs['frame'] == req['anchor'] == row['anchor'] == packet['ids'][-1]
            assert obs['time_s'] == times[-1] and digest(wide) == row['rgb_sha256']
            assert np.array_equal(req['times_s'][-4:], times) and np.array_equal(req['ids'][-4:], packet['ids'])
            assert (abs(np.diff(times)-.1) < .035).all() and 0 <= times[-1]-req['speed_time_s'][-1] <= .1
            dt, speed = float(np.diff(times)[-1]), req['speed_mps'][-1]
            rgb = torch.from_numpy(wide).permute(0, 3, 1, 2).float()/127.5-1
            kw = torch.tensor(k, dtype=torch.float32)
            kw[0, 2] += 192
            # No learned depth in this CPU fit. Rotation-only alignment uses observed RGB.
            shift = _registration((rgb+1)*.5, kw, torch.zeros(256, 832), torch.zeros(3))
            bg = float(torch.rad2deg(torch.atan(shift[-1, 0]/kw[0, 0])))
            tracks = []
            matched = 0
            for box in obs['boxes']:
                m = match(rgb, box, k, bg, dt)
                if m is None:
                    continue
                matched += 1
                frames = project(box, m, k, req['yaw_right_deg'])
                if frames:
                    tracks.append(dict(key=key, route=row['route'], box=box, motion=m, dt=dt,
                        speed_mps=speed, x=features(box, m, speed, dt), frames=frames,
                        position=[], contour=[], velocity=[]))
            # Future arrays are first read after all historical features and proposals are fixed.
            det = read(future)
            truth, clock = packet['target'], packet['target_times']
            assert det['purpose'] == 'training loss only' and det['key'] == key and det['stats'] == train[key]
            assert det['model']['sha256'] == obs['model']['sha256']
            assert det['stats']['target_sha256'] == row['target_sha256'] == digest(truth)
            assert np.array_equal(packet['target_ids'][1:], det['ids']) and len(det['detections']) == 8
            assert clock[0] == times[-1] and (abs(np.diff(clock)-.1) < .01).all()
            y = torch.from_numpy(truth[1:]).permute(0, 3, 1, 2).float()/127.5-1
            labels(tracks, rgb[-1], y, det['detections'], clock[1:])
        items.extend(tracks)
        windows.append(dict(key=key, route=row['route'], current=len(obs['boxes']), matched=matched,
            visible=len(tracks), future=det['stats']['boxes'], bg_deg=bg,
            files={str(p.relative_to(ROOT)):sha(p) for p in (path, cut, future)}))
    return items, windows


def fit():
    torch.set_num_threads(2)
    torch.manual_seed(17)
    if CKPT.exists():
        raise FileExistsError(CKPT)
    items, windows = training_data()
    x = torch.tensor([tr['x'] for tr in items], dtype=torch.float32)
    y = torch.tensor([tr['target'] for tr in items], dtype=torch.float32)
    routes = Counter(tr['route'] for tr in items)
    w = torch.tensor([1/routes[tr['route']] for tr in items])
    w /= w.sum()
    net = nn.Linear(len(FEATURES), 1)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.)
    history = []
    for step in range(1, EPOCHS+1):
        opt.zero_grad(set_to_none=True)
        logits = net(x).flatten()
        loss = w @ F.binary_cross_entropy_with_logits(logits, y, reduction='none') + L2*net.weight.square().sum()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        history.append(dict(step=step, objective=float(loss.detach()), grad=float(norm)))
    with torch.no_grad():
        scores = net(x).flatten().sigmoid()
        assert torch.isfinite(scores).all()
        for tr, val in zip(items, scores.tolist(), strict=True):
            tr['score'] = val
        cfg = dict(architecture='linear + sigmoid', inputs=FEATURES, parameters=net.weight.numel()+1,
            loss='route-balanced BCE with equal mean of available position Dice, edge overlap and image velocity agreement',
            l2=L2, seed=17, epochs=EPOCHS, batch=len(items), optimizer='AdamW', lr=LR, weight_decay=0.,
            max_norm=1., resume_step=0, final_only=True, device='cpu', threads=torch.get_num_threads(),
            python=platform.python_version(), torch=str(torch.__version__), numpy=str(np.__version__),
            machine=platform.machine(), command='CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=17 python3 -B -m V3.visibility.track_head',
            stages=dict(driving='frozen', depth='no training', display='vehicle retention head only'),
            code=sha(Path(__file__)), windows=windows, hashes={p:sha(ROOT/p) for p in (
                'V3/memory/motion.py', 'V3/revision/memory.py', 'runs/v3-memory-20261213/data/index.json',
                'runs/v3-memory-20261213/data/requests.json', 'runs/v3-memory-20261213/vehicles/train.json')})
        counts = dict(windows=len(windows), routes=len({r['route'] for r in windows}),
            cutoff=sum(r['current'] for r in windows), future=sum(r['future'] for r in windows),
            matched=sum(r['matched'] for r in windows), supervised_windows=sum(bool(r['visible']) for r in windows),
            supervised_routes=len(routes), tracks=len(items), moving=sum(abs(t['motion']['deg_s']) >= 2.5 for t in items),
            tracks_with_contour=sum(bool(t['contour']) for t in items),
            tracks_with_velocity=sum(bool(t['velocity']) for t in items),
            **{n:sum(len(t[n]) for t in items) for n in ('position', 'contour', 'velocity')})
        metrics = dict(score_mean=float(scores.mean()), score_min=float(scores.min()), score_max=float(scores.max()),
            weighted_mse=float(w @ (y-scores).square()), constant_mse=float(w @ (y-w@y).square()))
        OUT.mkdir(parents=True, exist_ok=True)
        tmp = CKPT.with_suffix('.tmp')
        torch.save(dict(config=cfg, epoch=EPOCHS, step=EPOCHS, model=net.state_dict(), optimizer=opt.state_dict(),
                        rng=torch.get_rng_state(), history=history), tmp)
        tmp.replace(CKPT)
        save(OUT/'tracks.json', items)
        save(OUT/'steps.json', history)
        save(OUT/'summary.json', dict(config=cfg, counts=counts, train_only=True, metrics=metrics,
            caveats='Weak single-camera YOLO associations, image edges and apparent velocity only. '
                    'Training uses rotation-only background registration. Missing detections can reduce scores.',
            sha256=sha(CKPT), tracks_sha256=sha(OUT/'tracks.json'), first=history[0], last=history[-1]))
        print(counts, metrics)


if __name__ == '__main__':
    fit()
