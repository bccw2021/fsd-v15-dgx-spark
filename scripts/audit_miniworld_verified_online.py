"""Bounded independent CPU audit of two exposed development replay clips.

Select the first and worst LPIPS-delta fully paired windows per clip, independently decode source
HEVC, compare lossless observations, and recompute metrics. SSIM uses a literal
11x11 Gaussian CPU convolution (the scorer uses scipy gaussian_filter), PSNR
starts with integer pixel differences, LPIPS is recomputed one frame per batch,
and trajectory rotation uses quaternion/vector products instead of a matrix.
This verifies saved evidence/calculation, not model safety or generalization.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
DEFAULT_RUN = ROOT/'runs/miniworld-verified-online-20261208'
CLIPS = {
    'day': ('99c94dc769b5d96e|2018-08-08--11-11-16', '35'),
    'night': ('b0c9d2329ad1606b|2018-08-16--21-52-30', '5'),
}
TOLERANCES = {'ssim': 2e-6, 'psnr_db': 2e-5, 'lpips': 2e-6, 'trajectory_m': 1e-8}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''): h.update(block)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


class Checks:
    def __init__(self): self.count = 0; self.max_error = {}
    def require(self, value, message):
        self.count += 1
        if not value: raise AssertionError(message)
    def close(self, actual, expected, tolerance, label):
        a, b = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
        self.require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), label+' shape/finite')
        error = float(np.max(np.abs(a-b))) if a.size else 0.
        self.max_error[label] = max(error, self.max_error.get(label, 0.))
        self.require(error <= tolerance, f'{label}: {error} > {tolerance}')


def select_windows(run, per_clip):
    rows = []
    for path in sorted((run/'evaluations').glob('*.json')):
        row = read(path)
        if row.get('video_status') == 'paired' and row.get('trajectory_status') == 'paired': rows.append(row)
    selected = {}
    for clip in CLIPS:
        available = sorted((r for r in rows if r['clip'] == clip), key=lambda r: r['sequence'])
        if not available:
            selected[clip] = []
            continue
        worst = max(available, key=lambda r: (r['video']['delta']['lpips'], -r['sequence']))
        chosen = [worst] if per_clip == 1 else [available[0]]
        if per_clip == 2:
            if worst['id'] != chosen[0]['id']:
                chosen.append(worst)
            elif len(available) > 1:
                chosen.append(available[1])
        selected[clip] = chosen
    return selected, all(len(v) == per_clip for v in selected.values())


def independent_ssim_uint8(prediction, truth):
    """Same SSIM formula, independently implemented full Gaussian convolution."""
    import torch
    from torch.nn import functional as F
    a = torch.from_numpy(np.ascontiguousarray(prediction.transpose(2, 0, 1))).to(torch.float64)[None]/255.
    b = torch.from_numpy(np.ascontiguousarray(truth.transpose(2, 0, 1))).to(torch.float64)[None]/255.
    axis = torch.arange(-5, 6, dtype=torch.float64)
    g = torch.exp(-axis.square()/(2*1.5**2)); g /= g.sum()
    kernel = (g[:, None]*g[None, :])[None, None].repeat(3, 1, 1, 1)
    means = F.conv2d(torch.cat((a, b, a*a, b*b, a*b)), kernel, groups=3)
    ma, mb, aa, bb, ab = means.unbind(0)
    va, vb = (aa-ma*ma).clamp_min(0), (bb-mb*mb).clamp_min(0)
    covariance = ab-ma*mb
    value = ((2*ma*mb+.01**2)*(2*covariance+.03**2)
             / ((ma*ma+mb*mb+.01**2)*(va+vb+.03**2)))
    return float(value.mean())


def independent_psnr_uint8(prediction, truth):
    difference = prediction.astype(np.int16)-truth.astype(np.int16)
    mse = float(np.mean(difference.astype(np.float64)**2))/65025.
    return -10*math.log10(max(mse, 1e-12))


def independent_lpips(metric, prediction, truth):
    import torch
    values = []
    with torch.inference_mode():
        for a, b in zip(prediction, truth):
            x = torch.tensor(a.transpose(2, 0, 1).copy(), dtype=torch.float32)[None]/255.
            y = torch.tensor(b.transpose(2, 0, 1).copy(), dtype=torch.float32)[None]/255.
            values.append(float(metric(x, y, normalize=True).reshape(-1)[0]))
    return values


def decoded_frames(directory, required):
    """Fresh source decoding; does not call the production resize/reader helper."""
    import av
    from PIL import Image
    values = {}
    with av.open(str(directory/'video.hevc'), format='hevc') as container:
        container.streams.video[0].thread_count = 1
        for index, frame in enumerate(container.decode(video=0)):
            if index in required:
                image = frame.to_image().convert('RGB')
                if image.size != (1164, 874): raise AssertionError('Unexpected raw EON image geometry')
                values[index] = {
                    'video': np.asarray(image.crop((1, 105, 1163, 769)).resize((448, 256), Image.Resampling.BILINEAR)).copy(),
                    'driver': np.asarray(image.resize((256, 192), Image.Resampling.BILINEAR)).copy(),
                }
            if index >= max(required): break
    if set(values) != set(required): raise AssertionError('Requested source frames unavailable')
    return values


def independent_reference(directory, anchor, check, recorded):
    names = ('global_pose/frame_times', 'global_pose/frame_positions', 'global_pose/frame_orientations')
    arrays = [np.load(directory/name, allow_pickle=False).astype(np.float64) for name in names]
    times, positions, orientations = arrays; times = times.reshape(-1)
    for name in names:
        check.require(digest(directory/name) == recorded['raw_sha256'][name], 'raw pose identity '+name)
    check.require(positions.shape == (len(times), 3) and orientations.shape == (len(times), 4), 'raw pose shapes')
    check.require(anchor+80 < len(times), 'raw pose endpoint exists')
    q = orientations[anchor]
    check.require(np.isfinite(q).all() and abs(np.linalg.norm(q)-1) <= .01, 'anchor quaternion')
    q = q/np.linalg.norm(q)
    # Inverse quaternion rotation: v + 2*u x (u x v + w*v).
    w, u = q[0], -q[1:]
    indices = anchor+np.arange(1, 9)*10
    delta = positions[indices]-positions[anchor]
    local = delta+2*np.cross(u, np.cross(u, delta)+w*delta)
    target = local[:, :2]*[1., -1.]
    check.require(np.isfinite(target).all(), 'independent target finite')
    check.close(recorded['target_xy_m'], target, 1e-8, 'quaternion_reference_m')
    check.close(recorded['timestamp_s'], times[anchor], 0., 'anchor_pose_timestamp')
    check.close(recorded['future_timestamp_s'], times[indices], 0., 'future_pose_timestamp')
    check.close(recorded['future_frame_indices'], indices, 0., 'future_pose_indices')
    offsets = times[indices]-times[anchor]
    check.close(recorded['actual_offsets_s'], offsets, 1e-9, 'pose_offsets')
    check.require(np.max(np.abs(offsets-np.arange(1, 9)*.5)) <= .025+1e-7, 'pose horizon alignment')
    return target, times, offsets


def audit(run, selected):
    import torch
    from measure_miniworld_perceptual import load_metric
    torch.set_num_threads(2)
    c = Checks(); artifacts = {}; outputs = []; source_artifacts = {}
    plan_file = run/'evaluation-plan.json'; plan_sha = digest(plan_file)
    launch, scorer = read(run/'launch.json'), read(run/'scorer-launch.json')
    for label, record in [('worker', launch), ('scorer', scorer)]:
        c.require(record['evaluation_plan_sha256'] == plan_sha, label+' plan binding')
        for name, expected in record['source_sha256'].items():
            c.require(digest(ROOT/name) == expected, label+' current source '+name)
    metric, identity = load_metric(ROOT/'.deps/miniworld')
    c.require(identity == scorer['metric'], 'LPIPS actual weights/package identity')
    all_predictions = [read(p) for p in sorted((run/'predictions').glob('*.json'))]
    admitted = [p for p in all_predictions if p['evaluation_admitted']]
    c.require(len({(p['route'], p['frame_index']) for p in admitted}) == len(admitted), 'admitted route-anchor uniqueness')
    c.require(len(admitted) <= 256, 'admission cap')
    for clip, evaluations in selected.items():
        source = read(run/('source-'+clip+'.json'))
        route, segment = CLIPS[clip]
        directory = Path(source['source_directory'])
        c.require(source['route'] == route and source['clip'] == clip, 'fixed development clip identity')
        c.require(directory.parts[-2:] == (route, segment), 'only the two declared dev source directories')
        video_file = directory/'video.hevc'
        c.require(Path(source['source_video_path']) == video_file, 'source video path binding')
        video_sha = digest(video_file)
        c.require(video_sha == source['video_sha256_from_export_manifest'], 'fresh full source HEVC SHA256 matches export manifest')
        c.require(video_file.stat().st_size == source['source_video_bytes'], 'source video bytes')
        metadata_sha = {name: digest(directory/name) for name in source['metadata_sha256']}
        c.require(metadata_sha == source['metadata_sha256'], 'source timestamp and past CAN metadata identity')
        source_artifacts[clip] = {'source_directory': str(directory), 'video_sha256': video_sha,
            'video_digest_recomputed': True, 'source_metadata_sha256': metadata_sha,
            'source_record_sha256': digest(run/('source-'+clip+'.json'))}
        predictions = [read(run/'predictions'/(e['id']+'.json')) for e in evaluations]
        required = set()
        for p in predictions:
            required.update(p['history_frame_indices']); required.update(p['driver_history_frame_indices'])
            required.update(p['frame_index']+np.arange(1, 9)*2)
        decoded = decoded_frames(directory, required)
        for p, result in zip(predictions, evaluations):
            sid = p['id']; anchor = p['frame_index']; epoch = p['epoch']
            c.require(p['evaluation_admitted'] and p['clip'] == clip and p['route'] == route, sid+' admitted identity')
            c.require(p['source_directory'] == source['source_directory'], sid+' source directory')
            c.require(sid == f'e{epoch:05d}-s{p["sequence"]:06d}', sid+' sample identity')
            c.require(p['evaluation_plan_sha256'] == plan_sha, sid+' prediction plan')
            pred_path = run/'predictions'/(sid+'.json')
            c.require(result['provenance']['prediction_json_sha256'] == digest(pred_path), sid+' prediction binding')
            raw_path = run/p['raw_file']; c.require(digest(raw_path) == p['raw_sha256'], sid+' lossless prediction binding')
            with np.load(raw_path, allow_pickle=False) as z:
                raw = {key: z[key].copy() for key in z.files}
            prediction = raw['prediction']
            c.require(prediction.dtype == np.uint8 and prediction.shape == (9, 256, 448, 3), sid+' prediction shape/dtype')
            c.require(np.array_equal(raw['anchor_rgb'], decoded[anchor]['video']), sid+' anchor raw-video exact')
            for kind, indices, key in [('video', p['history_frame_indices'], 'history_rgb'),
                                       ('driver', p['driver_history_frame_indices'], 'driver_history_rgb')]:
                c.require(np.array_equal(raw[key], np.stack([decoded[i][kind] for i in indices])), sid+' observed '+kind+' raw-video exact')
            reference = result['trajectory']['reference']
            target_xy, times, offsets = independent_reference(directory, anchor, c, reference)
            c.close(p['source_timestamp_s'], times[anchor], 0., 'prediction_anchor_timestamp')
            publication = read(run/'publication'/(sid+'.json'))
            truth = []
            for kind, stride, horizon in [('video', 2, .1), ('driver', 10, .5)]:
                for j in range(8):
                    index = anchor+(j+1)*stride
                    arrival_file = run/'arrivals'/f'e{epoch:05d}'/f'{index:06d}.json'
                    arrival = read(arrival_file)
                    c.require((arrival['epoch'], arrival['clip'], arrival['route'], arrival['frame_index']) ==
                              (epoch, clip, route, index), sid+' arrival identity')
                    c.close(arrival['timestamp_s'], times[index], 0., 'arrival_source_timestamp')
                    c.require(abs(arrival['timestamp_s']-times[anchor]-(j+1)*horizon) <= .025+1e-7, sid+' arrival alignment')
                    c.require(arrival['captured_monotonic']+1e-6 >= arrival['source_due_monotonic'], sid+' no early reference availability')
                    artifacts[str(arrival_file.relative_to(run))] = digest(arrival_file)
                    if kind == 'video':
                        image_file = run/arrival['rgb_file']
                        c.require(digest(image_file) == arrival['rgb_sha256'], sid+' observed image hash')
                        image = np.load(image_file, allow_pickle=False)
                        c.require(image.dtype == np.uint8 and image.shape == (256, 448, 3), sid+' reference image dtype')
                        c.require(np.array_equal(image, decoded[index]['video']), sid+' target raw-video exact')
                        truth.append(image); artifacts[str(image_file.relative_to(run))] = digest(image_file)
                        frame = result['frames'][j]
                        c.require(frame['frame_index'] == index, sid+' scored frame ID')
                        c.close(frame['target_timestamp_s'], times[index], 0., 'scored_frame_timestamp')
                        lateness = (publication['published_at_unix']-arrival['source_due_at_unix'])*1000
                        c.close(frame['publish_lateness_ms'], max(0., lateness), 1e-7, 'publication_lateness_ms')
                        c.require(frame['publication_late'] == (lateness > 0), sid+' publication late flag')
            truth = np.stack(truth); baseline = np.repeat(raw['anchor_rgb'][None], 8, axis=0)
            ref_file = run/result['video']['reference_file']
            c.require(digest(ref_file) == result['video']['reference_sha256'], sid+' reference NPZ identity')
            with np.load(ref_file, allow_pickle=False) as z:
                c.require(np.array_equal(z['truth'], truth) and np.array_equal(z['repeat_current'], baseline), sid+' saved reference arrays')
            methods = {'model': prediction[1:], 'repeat_current': baseline}
            values = {}
            for method, pixels in methods.items():
                perceptual = independent_lpips(metric, pixels, truth)
                metrics = [{'lpips': perceptual[j], 'ssim': independent_ssim_uint8(a, b),
                            'psnr_db': independent_psnr_uint8(a, b)} for j, (a, b) in enumerate(zip(pixels, truth))]
                for j, values_at_frame in enumerate(metrics):
                    for key, value in values_at_frame.items():
                        c.close(value, result['frames'][j]['metrics'][method][key], TOLERANCES[key], key)
                values[method] = {k: float(np.mean([m[k] for m in metrics])) for k in TOLERANCES if k != 'trajectory_m'}
                for key, value in values[method].items(): c.close(value, result['video'][method][key], TOLERANCES[key], key)
            paths = np.asarray(p['driver']['trajectories'], dtype=np.float64)
            scores = np.asarray(p['driver']['scores']); selected_index = int(scores.argmax())
            c.require(selected_index == p['driver']['selected'], sid+' model-selected trajectory')
            distance = np.sqrt(np.sum((paths-target_xy[None])**2, axis=-1))
            ade, fde = distance.mean(1), distance[:, -1]
            c.close(result['trajectory']['top1_ADE_m'], ade[selected_index], 1e-8, 'top1_ADE_m')
            c.close(result['trajectory']['top1_FDE_m'], fde[selected_index], 1e-8, 'top1_FDE_m')
            oracle = result['trajectory']['oracle']
            for key, value in [('minADE_m', ade.min()), ('FDE_at_minADE_m', fde[ade.argmin()]), ('minFDE_m', fde.min())]:
                c.close(oracle[key], value, 1e-8, 'oracle_'+key)
            for ds, prefix in [(np.arange(1, 9)*.5, 'CAN_CV'), (offsets, 'CAN_CV_actual_dt')]:
                base_xy = np.column_stack((p['speed_mps']*ds, np.zeros(8)))
                error = np.sqrt(np.sum((base_xy-target_xy)**2, axis=1))
                c.close(result['trajectory'][prefix+'_ADE_m'], error.mean(), 1e-8, prefix+'_ADE_m')
                c.close(result['trajectory'][prefix+'_FDE_m'], error[-1], 1e-8, prefix+'_FDE_m')
            trace = p['feature_trace']; calls = trace['calls']
            c.require(len(calls) == 8 and len({r['encoder_object_id'] for r in calls}) == 1, sid+' eight actual shared-object encoder calls')
            c.require([r['consumer'] for r in calls] == ['video']*4+['driver']*4, sid+' consumer order')
            c.require([r['kv_cache_used'] for r in calls] == [True]*4+[False]*4, sid+' distinct cache modes')
            c.require([r['frame_index'] for r in calls] == p['history_frame_indices']+p['driver_history_frame_indices'], sid+' actual encoding frame IDs')
            c.require(trace['driver_input']['producer_call_ids'] == [r['call_id'] for r in calls[4:]], sid+' driver producer binding')
            c.require(trace['driver_input']['shape'] == [1, 4, 8, 384] and not trace['shared_features'], sid+' native driver feature contract')
            for path in [pred_path, raw_path, run/'evaluations'/(sid+'.json'), ref_file, run/'publication'/(sid+'.json')]:
                artifacts[str(path.relative_to(run))] = digest(path)
            outputs.append({'id': sid, 'clip': clip, 'future_frames': 8, 'independent_metrics': values,
                            'top1_ADE_m': float(ade[selected_index]), 'top1_FDE_m': float(fde[selected_index])})
    c.require(not torch.cuda.is_initialized(), 'CPU-only audit did not initialize CUDA')
    return {'status': 'passed', 'checks': c.count, 'max_absolute_error': c.max_error,
            'windows': outputs, 'artifact_sha256': artifacts, 'source_artifacts': source_artifacts, 'gpu_used': False,
            'source_sha256': {'audit_code': digest(__file__), 'worker_launch': digest(run/'launch.json'),
                'scorer_launch': digest(run/'scorer-launch.json'), 'evaluation_plan': plan_sha},
            'limitations': ['Each exposed dev clip: first paired window plus worst model-minus-repeat LPIPS window at selection time; diagnostic selection, not aggregate quality evidence',
                'Same metric definitions independently implemented; not independent physical measurements',
                'LPIPS uses the same official weights, batch1 instead of scorer batch4',
                'Trace tensor hashes attest recorded runtime calls; this audit does not rerun either learned model',
                'No independent-test, driving safety, real-time or FSD equivalence conclusion'],
            'overall_passed': False, 'independent_generalization_passed': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--per-clip', type=int, default=2, choices=(1, 2))
    parser.add_argument('--metadata-only', action='store_true')
    args = parser.parse_args(); run = args.run.resolve()
    selected, ready = select_windows(run, args.per_clip)
    plan = {'schema': 'miniworld-online-independent-audit-plan-v1', 'per_clip': args.per_clip,
        'selection': 'Per fixed dev clip: first paired by sequence plus largest model-minus-repeat LPIPS (tie earliest; if same as first use second earliest). For per_clip=1 select largest delta only. Selection is diagnostic, not representative.',
        'selected_ids': {k: [r['id'] for r in v] for k, v in selected.items()}, 'ready': ready,
        'tolerances': TOLERANCES, 'implementation': {'ssim': 'FP64 CPU conv2d with explicit Gaussian11 sigma1.5, valid, RGB mean',
            'psnr': 'Integer uint8 differences, FP64 square mean /65025', 'lpips': 'official SqueezeNet, CPU batch1',
            'trajectory': 'Quaternion conjugate vector cross-products; fixed anchor device axes'},
        'source_sha256': digest(__file__), 'no_gpu': True, 'no_independent_test': True}
    if args.metadata_only or not ready:
        print(json.dumps({**plan, 'status': 'metadata_ready' if ready else 'pending_paired_windows'}, ensure_ascii=False))
        return
    out = run/'independent-audit.json'
    if out.exists(): raise FileExistsError('Independent audit exists; preserve its evidence')
    write(run/'independent-audit-plan.json', plan)
    started = time.perf_counter()
    try:
        result = audit(run, selected)
    except Exception as error:
        write(run/'independent-audit-failure.json', {'status': 'failed', 'type': type(error).__name__,
            'error': str(error), 'audit_code_sha256': digest(__file__), 'elapsed_s': time.perf_counter()-started})
        raise
    result.update(schema='miniworld-online-independent-audit-v1', elapsed_s=time.perf_counter()-started,
                  created_utc=datetime.now(timezone.utc).isoformat(), plan_sha256=digest(run/'independent-audit-plan.json'))
    write(out, result)
    print(json.dumps({k: result[k] for k in ('status', 'checks', 'elapsed_s', 'max_absolute_error', 'overall_passed')}, ensure_ascii=False))


if __name__ == '__main__': main()
