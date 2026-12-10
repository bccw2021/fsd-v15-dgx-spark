"""Prepare a route-disjoint, single-front-camera pilot from local comma2k19 ZIPs.

This is a separate camera-origin experiment, not a six-camera nuScenes adapter.
Poses are labels only. Inputs are four RGB frames and latest-past CAN speed.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import platform
import shutil
import shlex
import sys
import time
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def camera_from_ecef(q):
    """Hamilton wxyz; transpose standard R, as upstream camera.device_from_ecef.

    https://github.com/commaai/comma2k19/blob/master/utils/camera.py#L82
    Returns camera/device forward-right-down from ECEF for column vectors.
    """
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1) > .01:
        raise ValueError('Invalid orientation quaternion')
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y+z*w), 2*(x*z-y*w)],
                     [2*(x*y-z*w), 1-2*(x*x+z*z), 2*(y*z+x*w)],
                     [2*(x*z+y*w), 2*(y*z-x*w), 1-2*(x*x+y*y)]])


def latest_past(times, values, query, max_age=.1):
    times, values, query = np.asarray(times), np.asarray(values), np.asarray(query)
    if len(times) != len(values) or len(times) == 0 or np.any(np.diff(times) < 0):
        raise ValueError('Invalid CAN timestamps')
    idx = np.searchsorted(times, query, side='right') - 1
    valid = (idx >= 0) & (query - times[idx.clip(0)] <= max_age)
    result = values[idx.clip(0)]
    return result, valid, times[idx.clip(0)]


def rank(text, seed):
    return hashlib.sha256(f'{seed}:{text}'.encode()).hexdigest()


def select_segments(snapshot, train_routes, val_routes, seed, all_segments=False):
    routes = defaultdict(list)
    for archive in sorted((snapshot/'raw_data').glob('*.zip')):
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                if name.endswith('/video.hevc'):
                    route = Path(name).parts[1]
                    routes[route].append((archive, str(Path(name).parent)))
    # Group by recording day as well as route; same-day routes cannot leak.
    split = {r: ('val' if int(rank(r.split('|')[1][:10], seed)[:8], 16) % 5 == 0
                 else 'train') for r in routes}
    result = []
    for part, limit in [('train', train_routes), ('val', val_routes)]:
        eligible = sorted((r for r in routes if split[r] == part), key=lambda r: rank(r, seed))
        if not all_segments and len(eligible) < limit:
            raise ValueError(f'Only {len(eligible)} routes in {part}')
        for route in (eligible if all_segments else eligible[:limit]):
            candidates = sorted(routes[route], key=lambda pair: rank(pair[1], seed))
            for archive, folder in (candidates if all_segments else candidates[:1]):
                result.append({'split': part, 'route': route, 'archive': str(archive), 'folder': folder})
    return result, split


def reuse_segment(entry, prior, prior_root, output, encoder_spec):
    """Reuse independently encoded images after verifying identity and hashes."""
    matches = [e for e in prior['segments'] if e['folder'] == entry['folder']]
    if not matches:
        return None
    old = matches[0]
    if old['split'] != entry['split'] or prior['encoder'] != encoder_spec:
        raise ValueError('Cached split or encoder mismatch')
    for suffix, hash_key in [('features.npy', 'features_sha256'), ('rgb.npy', 'rgb_sha256')]:
        source = prior_root/f"{old['key']}-{suffix}"
        if digest(source) != old[hash_key]:
            raise ValueError('Cached artifact hash mismatch')
        shutil.copyfile(source, output/source.name)
    preview = prior_root/f"{old['key']}-preview.jpg"
    if preview.is_file():
        shutil.copyfile(preview, output/preview.name)
    return ({**old, **entry, 'reused_from': str(prior_root)},
            [w for w in prior['windows'] if w['segment'] == old['key']])


def save_json(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, separators=(',', ':'))+'\n')
    os.replace(temporary, path)


def commit_segment(output, record, windows, manifest):
    record = {**record, 'encoder_sha256':manifest['encoder']['weights_sha256'],
              'preparation_code_sha256':manifest['code_sha256']}
    save_json(output/'segment-records'/f"{record['key']}.json", {'segment':record,'windows':windows})
    manifest['segments'].append(record)
    manifest['windows'].extend(windows)


def build_windows(times, positions, orientations, selected, speeds, speed_valid, speed_times):
    windows, rejected = [], Counter()
    for end in range(3, len(selected)-8):
        history = np.arange(end-3, end+1)
        future = np.arange(end+1, end+9)
        ids = selected[np.r_[history, future]]
        if np.any((np.diff(times[ids]) < .45) | (np.diff(times[ids]) > .55)):
            rejected['sample_gap'] += 1
            continue
        if np.any((np.diff(times[ids[0]:ids[-1]+1]) < .025) |
                  (np.diff(times[ids[0]:ids[-1]+1]) > .075)):
            rejected['native_gap'] += 1
            continue
        if not speed_valid[history].all():
            rejected['no_recent_past_CAN'] += 1
            continue
        current = selected[end]
        rotation = camera_from_ecef(orientations[current])
        delta = positions[selected[future]] - positions[current]
        local = delta @ rotation.T
        xy = local[:, :2] * [1, -1]
        dt = times[selected[future]] - times[current]
        can_cv = np.column_stack((speeds[end]*dt, np.zeros(8)))
        past_delta = (positions[current] - positions[selected[end-1]]) @ rotation.T
        past_xy_velocity = past_delta[:2]*[1,-1] / (times[current]-times[selected[end-1]])
        windows.append({'frame_index': int(current), 'history': history.tolist(),
                        'future_indices': selected[future].tolist(), 'target_xy_m': xy.tolist(),
                        'future_dt_s': dt.tolist(), 'history_dt_s': (times[selected[history]]-times[current]).tolist(),
                        'speed_mps': speeds[history].tolist(), 'speed_timestamp_s': speed_times[history].tolist(),
                        'history_timestamp_s': times[selected[history]].tolist(),
                        'can_cv_xy_m': can_cv.tolist(),
                        'offline_pose_cv_xy_m': (dt[:, None]*past_xy_velocity).tolist()})
    return windows, dict(rejected)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--snapshot', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--train-routes', type=int, default=24)
    cli.add_argument('--val-routes', type=int, default=8)
    cli.add_argument('--seed', type=int, default=17)
    cli.add_argument('--device', default='cuda')
    cli.add_argument('--reuse-data', type=Path, help='Verified cache from an earlier preparation')
    cli.add_argument('--all-segments', action='store_true', help='All cached routes and segments, with held-out days')
    cli.add_argument('--resume', action='store_true', help='Resume verified completed segments in output')
    args = cli.parse_args()
    if args.output.exists() and not args.resume:
        raise FileExistsError('Choose a new preparation directory')
    if min(args.train_routes, args.val_routes) < 1:
        raise ValueError('Both splits must contain routes')
    import av
    import torch
    from torch.nn import functional as F
    from PIL import Image
    from depthpro2_reference_depth import ROOT as APPLE_ROOT, DepthPro2
    from depth_pro_2.model import IMAGENET_MEAN, IMAGENET_STD
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'segment-records').mkdir(exist_ok=True)
    selected_segments, all_split = select_segments(args.snapshot, args.train_routes, args.val_routes, args.seed, args.all_segments)
    preparation = {'snapshot_revision': args.snapshot.name, 'seed':args.seed, 'all_segments':args.all_segments,
                   'selected_segments':selected_segments, 'feature_contract':'DepthPro2-S-fp32-192x256-pool2x4-independent-v1'}
    prep_path = args.output/'preparation.json'
    if args.resume and (not prep_path.exists() or json.loads(prep_path.read_text()) != preparation):
        raise ValueError('Resume preparation configuration mismatch')
    save_json(prep_path,preparation)
    prior = json.loads((args.reuse_data/'manifest.json').read_text()) if args.reuse_data else None
    if prior and (prior['seed'] != args.seed or Path(prior['snapshot']).name != args.snapshot.name
                  or prior['route_split'] != all_split):
        raise ValueError('Reuse seed, snapshot or route split mismatch')
    model_path = APPLE_ROOT/'models/DepthPro2-S'
    apple = DepthPro2.from_pretrained(str(model_path), strict=True, local_files_only=True)
    encoder = apple.encoder.eval().requires_grad_(False).to(args.device)
    del apple
    mean = torch.tensor(IMAGENET_MEAN, device=args.device)[None,:,None,None]
    std = torch.tensor(IMAGENET_STD, device=args.device)[None,:,None,None]
    manifest = {'schema': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
                'command': shlex.join([sys.executable,*sys.argv]), 'snapshot': str(args.snapshot),
                'seed': args.seed, 'route_split': all_split, 'segments': [], 'windows': [], 'failures': [],
                'contract': {'history': 4, 'cameras': 1, 'candidates': 3, 'future': 8, 'image_hw': [192,256],
                             'sample_stride_frames': 10, 'nominal_step_s': .5,
                             'xy_frame': 'current camera/device origin; x forward, y left; meters',
                             'not_vehicle_center': True, 'navigation': 'unknown',
                             'poses_used_as_inputs': False, 'CAN_max_age_s': .1,
                             'exposure_note': 'indexed frame timestamps; independent shutter metadata unavailable',
                             'split': 'recording-day hash, complete routes', 'all_segments':args.all_segments},
                'encoder': {'name': 'DepthPro2-S frozen last patch features, adaptive average pool 2x4',
                            'weights': str(model_path/'model.safetensors'),
                            'weights_sha256': digest(model_path/'model.safetensors'),
                            'config_sha256': digest(model_path/'config.json'), 'dtype': 'float32', 'TF32': False},
                'environment': {'python': platform.python_version(), 'device': args.device,
                                'gpu': torch.cuda.get_device_name() if args.device.startswith('cuda') else None,
                                'versions': {n: version(n) for n in ['torch','numpy','av','pillow','timm','safetensors']}},
                'code_sha256': {str(Path(__file__)): digest(__file__)}}
    started = time.monotonic()
    for entry in selected_segments:
        try:
            key = rank(entry['folder'],args.seed)[:16]
            saved = args.output/'segment-records'/f'{key}.json'
            if args.resume and saved.is_file():
                completed = json.loads(saved.read_text())
                record, windows = completed['segment'], completed['windows']
                if record['folder'] != entry['folder'] or record['split'] != entry['split']:
                    raise ValueError('Completed segment identity mismatch')
                if record['encoder_sha256'] != manifest['encoder']['weights_sha256']:
                    raise ValueError('Completed segment encoder mismatch')
                for suffix,h in [('features.npy','features_sha256'),('rgb.npy','rgb_sha256')]:
                    if digest(args.output/f'{key}-{suffix}') != record[h]:
                        raise ValueError('Completed segment artifact changed')
                manifest['segments'].append(record);manifest['windows'].extend(windows)
                print(json.dumps({'restored':len(manifest['segments']),'selected':len(selected_segments)}),flush=True)
                continue
            reused = reuse_segment(entry, prior, args.reuse_data, args.output, manifest['encoder']) if prior else None
            if reused:
                record, windows = reused
                commit_segment(args.output,record,windows,manifest)
                save_json(args.output/'progress.json',{k:v for k,v in manifest.items() if k!='windows'})
                print(json.dumps({'reused':len(manifest['segments']), 'selected':len(selected_segments),
                                  'route':entry['route']}),flush=True)
                continue
            with zipfile.ZipFile(entry['archive']) as z:
                hashes = {}
                def read(suffix):
                    raw = z.read(entry['folder']+'/'+suffix)
                    hashes[suffix] = hashlib.sha256(raw).hexdigest()
                    return raw
                def arr(suffix):
                    return np.load(io.BytesIO(read(suffix)), allow_pickle=False)
                times = arr('global_pose/frame_times').reshape(-1)
                positions = arr('global_pose/frame_positions')
                orientations = arr('global_pose/frame_orientations')
                can_t = arr('processed_log/CAN/speed/t').reshape(-1)
                can_v = arr('processed_log/CAN/speed/value').reshape(-1)
                if positions.shape != (len(times),3) or orientations.shape != (len(times),4):
                    raise ValueError('Pose/frame length mismatch')
                if not all(np.isfinite(a).all() for a in [times,positions,orientations,can_t,can_v]):
                    raise ValueError('Nonfinite metadata')
                if np.any(np.diff(times) <= 0) or np.any((can_v < 0) | (can_v > 70)):
                    raise ValueError('Invalid times or speed')
                selected = np.arange(0,len(times),10)
                speeds, valid, speed_t = latest_past(can_t,can_v,times[selected])
                windows, rejected = build_windows(times,positions,orientations,selected,speeds,valid,speed_t)
                if not windows:
                    raise ValueError('No usable windows')
                rgb, count = [], 0
                native_hw = set()
                with av.open(io.BytesIO(read('video.hevc')), format='hevc') as video:
                    video.streams.video[0].thread_count = 4
                    for i, frame in enumerate(video.decode(video=0)):
                        count += 1
                        native_hw.add((frame.height,frame.width))
                        if i % 10 == 0:
                            rgb.append(np.array(frame.to_image().resize((256,192),Image.Resampling.BILINEAR)))
                if count != len(times) or len(rgb) != len(selected):
                    raise ValueError(f'Decode/pose mismatch {count} vs {len(times)}')
            rgb = np.stack(rgb)
            features = []
            with torch.inference_mode():
                for frame in rgb:
                    x = torch.from_numpy(frame.copy()).permute(2,0,1)[None].to(args.device).float()/255
                    taps, (h,w) = encoder.encode((x-mean)/std)  # one image: no cross-frame lookahead
                    features.append(F.adaptive_avg_pool2d(taps[-1].transpose(1,2).reshape(1,-1,h,w),(2,4)).flatten(1).cpu().numpy()[0])
            key = rank(entry['folder'],args.seed)[:16]
            np.save(args.output/f'{key}-rgb.npy',rgb,allow_pickle=False)
            np.save(args.output/f'{key}-features.npy',np.stack(features),allow_pickle=False)
            Image.fromarray(rgb[len(rgb)//2]).save(args.output/f'{key}-preview.jpg')
            # Diagnostic only: check orientation using measured past motion, never an input.
            local_v = np.stack([camera_from_ecef(orientations[i]) @ ((positions[i]-positions[i-10])/(times[i]-times[i-10]))
                                for i in selected[1:]])
            moving = np.linalg.norm(local_v,axis=1)>3
            forward_fraction = float(np.mean(local_v[moving,0] > 0)) if moving.any() else None
            if forward_fraction is not None and forward_fraction < .95:
                raise ValueError(f'Orientation sanity failed: forward fraction {forward_fraction}')
            record = {**entry, 'key': key, 'decoded_frames': count, 'sampled_images':len(rgb), 'native_hw': sorted(native_hw),
                      'windows':len(windows), 'rejected_windows':rejected, 'member_sha256':hashes,
                      'features_sha256':digest(args.output/f'{key}-features.npy'),
                      'rgb_sha256':digest(args.output/f'{key}-rgb.npy'),
                      'forward_motion_fraction':forward_fraction,
                      'median_local_velocity_frd_mps':np.median(local_v,axis=0).tolist()}
            windows = [{**window,'segment':key,'route':entry['route'],'split':entry['split'],
                        'token':f"{entry['folder']}:{window['frame_index']}"} for window in windows]
            commit_segment(args.output,record,windows,manifest)
            print(json.dumps({'prepared':len(manifest['segments']), 'selected':len(selected_segments),
                              'split':entry['split'],'route':entry['route'],'windows':len(windows),
                              'elapsed_s':round(time.monotonic()-started,1)}),flush=True)
        except (ValueError, OSError, RuntimeError, zipfile.BadZipFile) as error:
            manifest['failures'].append({**entry,'error':str(error)})
            print(json.dumps({'rejected_segment':entry,'error':str(error)}),flush=True)
        save_json(args.output/'progress.json',{k:v for k,v in manifest.items() if k!='windows'})
    manifest['coverage'] = {s:{'windows':sum(w['split']==s for w in manifest['windows']),
                               'routes':len({w['route'] for w in manifest['windows'] if w['split']==s}),
                               'segments':sum(e['split']==s for e in manifest['segments'])} for s in ['train','val']}
    if any(v['windows']==0 for v in manifest['coverage'].values()):
        raise ValueError('Empty train or val; inspect progress.json')
    manifest['elapsed_s'] = time.monotonic()-started
    save_json(args.output/'manifest.json',manifest)
    print(json.dumps({'complete':True,'coverage':manifest['coverage'],'failures':len(manifest['failures'])}),flush=True)


if __name__ == '__main__':
    main()
