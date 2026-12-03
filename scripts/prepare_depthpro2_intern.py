"""Stream all cached InternData-N1 R2R scenes into causal RGB-D training data."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile
import time

import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.navdp_intern_data import CAMERAS, digest, letterbox, robot_poses, save_json, scene_split, valid_starts
from scripts.depthpro2_uve import rgb_encoder, encode_rgb


class HashReader:
    def __init__(self, file):
        self.file, self.hash = file, hashlib.sha256()
    def read(self, n=-1):
        result = self.file.read(n)
        self.hash.update(result)
        return result


def prepare_scene(archive, out, split, model, device, batch_size, grid, identity):
    scene = archive.name.removesuffix('.tar.gz')
    staging = out/'staging'/scene
    if staging.exists():
        shutil.rmtree(staging)  # only this run's incomplete derived scene cache
    staging.mkdir(parents=True)
    records, metadata, pending, errors = {}, {}, [], []
    decoded = Counter()

    def flush():
        if not pending:
            return
        image_batch = torch.as_tensor(np.stack([x[2] for x in pending]), device=device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == 'cuda'):
            features = encode_rgb(model, image_batch, grid).float().cpu().numpy().astype(np.float16)
        if not np.isfinite(features).all():
            raise ValueError('Nonfinite pretrained RGB features')
        for (key, frame, _), feature in zip(pending, features):
            record = records[key]
            output = np.load(staging/key/'rgb_features.npy', mmap_mode='r+')
            output[frame] = feature
            output.flush()
            del output
            record['rgb_valid'][frame] = True
        pending.clear()

    def get_record(episode, camera):
        key = f'{episode:06d}/{camera}'
        if key not in records:
            if episode not in metadata:
                raise ValueError(f'Archive images precede their parquet metadata: {scene}/{episode}')
            table = metadata[episode]
            n = len(table['timestamp'])
            poses = np.asarray(table[f'pose.{camera}'], np.float64)
            if poses.shape != (n, 4, 4) or not np.isfinite(poses).all():
                raise ValueError('Invalid camera poses')
            if not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-5):
                raise ValueError('Invalid homogeneous pose')
            rotations = poses[:, :3, :3]
            if not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=.003):
                raise ValueError('Non-orthonormal pose rotation')
            folder = staging/key
            (folder/'depth').mkdir(parents=True)
            pitch = int(camera.split('_')[1].removesuffix('deg'))
            level = robot_poses(poses, pitch)
            np.save(folder/'poses.npy', level)
            mmap = np.lib.format.open_memmap(folder/'rgb_features.npy', mode='w+', dtype=np.float16,
                                            shape=(n, grid*grid, 384))
            mmap[:] = 0
            mmap.flush()
            del mmap
            records[key] = {'scene': scene, 'episode': episode, 'camera': camera, 'frames': n,
                            'split': split, 'path': f'scenes/{scene}/{key}', 'rgb_valid': np.zeros(n, bool),
                            'depth_valid': np.zeros(n, bool)}
        return key, records[key]

    begin = time.monotonic()
    with open(archive, 'rb') as raw:
        hashed = HashReader(raw)
        with gzip.GzipFile(fileobj=hashed) as decompressed:
            with tarfile.open(fileobj=decompressed, mode='r|') as tar:
                for member in tar:
                    if not member.isfile():
                        continue
                    name = Path(member.name)
                    if name.suffix == '.parquet':
                        episode = int(name.stem.removeprefix('episode_'))
                        table = pq.read_table(io.BytesIO(tar.extractfile(member).read())).to_pydict()
                        if not np.array_equal(table['frame_index'], np.arange(len(table['frame_index']))):
                            raise ValueError('Non-contiguous frame indexes')
                        if set(table['episode_index']) != {episode}:
                            raise ValueError('Episode ID mismatch')
                        metadata[episode] = table
                        continue
                    match = re.fullmatch(r'observation.images.(rgb|depth).(.+)', name.parent.name)
                    if not match or match[2] not in CAMERAS:
                        continue
                    frame_match = re.fullmatch(r'episode_(\d+)_(\d+)\.(jpg|png)', name.name)
                    if not frame_match:
                        raise ValueError(f'Unknown image name: {name}')
                    modality, camera = match.groups()
                    episode, frame = int(frame_match[1]), int(frame_match[2])
                    key, record = get_record(episode, camera)
                    if not 0 <= frame < record['frames']:
                        raise ValueError('Image index outside episode')
                    payload = tar.extractfile(member).read()
                    try:
                        image = Image.open(io.BytesIO(payload))
                        if modality == 'rgb':
                            array = letterbox(image.convert('RGB'))
                            if episode == 0 and frame < 16:
                                preview = staging/key/'rgb_contract'
                                preview.mkdir(exist_ok=True)
                                Image.fromarray(array).save(preview/f'{frame}.png')
                            pending.append((key, frame, array))

                        else:
                            if np.asarray(image).dtype != np.uint16:
                                raise ValueError('Depth image is not uint16 millimetres')
                            array = letterbox(image, depth=True)
                            reference = Path(identity['reference_data'])/'scenes'/scene/key/'depth'/f'{frame}.png'
                            target = staging/key/'depth'/f'{frame}.png'
                            if reference.is_file():
                                if not np.array_equal(array, np.asarray(Image.open(reference))):
                                    raise RuntimeError('Reference depth content differs from raw input')
                                os.link(reference, target)
                            else:
                                Image.fromarray(array).save(target, compress_level=1)
                            record['depth_valid'][frame] = True
                        decoded[modality] += 1
                    except (OSError, ValueError) as e:
                        errors.append({'member': member.name, 'reason': str(e)})
                    if len(pending) >= batch_size:
                        flush()
                    if (sum(decoded.values()) % 2000) == 0:
                        save_json(out/'preparation-progress.json', {'status': 'processing_scene', 'scene': scene,
                            'decoded': dict(decoded), 'elapsed_scene_seconds': time.monotonic()-begin})
            # Drain the gzip stream to validate trailer/CRC even after tar end blocks.
            while decompressed.read(1 << 20):
                pass
        source_hash = hashed.hash.hexdigest()
    flush()
    blob_hash = archive.resolve().name
    if len(blob_hash) == 64 and source_hash != blob_hash:
        raise ValueError(f'Archive SHA-256 disagrees with cached blob name: {scene}')
    complete = []
    rejection_counts = Counter()
    for key, record in records.items():
        poses = np.load(staging/key/'poses.npy')
        starts, rejected = valid_starts(poses, np.array(metadata[record['episode']]['timestamp']),
                                       record['rgb_valid'], record['depth_valid'])
        rejection_counts.update(rejected)
        record['rgb_frames'] = int(record.pop('rgb_valid').sum())
        record['depth_frames'] = int(record.pop('depth_valid').sum())
        record['starts'] = starts
        record['rejected_windows'] = rejected
        record['features_sha256'] = digest(staging/key/'rgb_features.npy')
        record['poses_sha256'] = digest(staging/key/'poses.npy')
        # Hash every derived depth image in numeric frame order.
        h = hashlib.sha256()
        for f in sorted((staging/key/'depth').glob('*.png'), key=lambda p: int(p.stem)):
            h.update(f.name.encode()); h.update(f.read_bytes())
        record['depth_tree_sha256'] = h.hexdigest()
        complete.append(record)
    result = {'scene': scene, 'archive': archive.name, 'source_sha256': source_hash,
              'source_bytes': archive.stat().st_size, 'split': split, 'episodes': complete,
              'unique_episodes': len(metadata), 'decoded': dict(decoded), 'decode_errors': errors,
              'rejected_windows': dict(rejection_counts), 'identity': identity,
              'seconds': time.monotonic()-begin}
    target = out/'scenes'/scene
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f'Uncommitted scene cache must be reviewed: {target}')
    os.replace(staging, target)
    save_json(out/'scene-records'/f'{scene}.json', result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--weights', type=Path, default=Path('Depth Pro 2/models/DepthPro2-S/model.safetensors'))
    p.add_argument('--reference-data', type=Path, default=Path('runs/navdp-intern-full-20261202/data'))
    p.add_argument('--device', default='cuda', choices=['cpu', 'cuda'])
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--rgb-grid', type=int, default=8)
    p.add_argument('--scene-limit', type=int, default=0, help='Only for a separately labelled real-data smoke check')
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    archives = sorted((args.snapshot/'vln_ce/traj_data/r2r').glob('*.tar.gz'), key=lambda a: a.stat().st_size)
    splits = scene_split([a.name.removesuffix('.tar.gz') for a in archives], args.seed)
    # Start with the smallest validation and training scenes for early verification.
    first = [next(a for a in archives if splits[a.name.removesuffix('.tar.gz')] == s) for s in ('train', 'val')]
    archives = first + [a for a in archives if a not in first]
    identity = {'snapshot': args.snapshot.name, 'weights_sha256': digest(args.weights), 'seed': args.seed,
                'rgb_grid': args.rgb_grid, 'image_size': 224, 'rgb_precision': 'fp32; fp16 cache',
                'memory': 8, 'horizon': 24, 'depth_m_per_unit': .001, 'reference_data': str(args.reference_data),
                'reference_manifest_sha256': digest(args.reference_data/'manifest.json'),
                'source_sha256': {name: digest(Path(__file__).parent/name) for name in
                    ('prepare_depthpro2_intern.py', 'depthpro2_uve.py', 'navdp_intern_data.py')}}
    upstream = Path('Depth Pro 2/code/src/depth_pro_2')
    identity.update(encoder='Depth Pro 2-S', temporal_mode='independent_single_frame', feature_layer='last reassembled block patch tokens', preprocessing='224x224 RGB letterbox; ImageNet normalization; pool8x8; TF32 disabled', weights_config_sha256=digest(args.weights.parent/'config.json'),
                    upstream_sha256={str(p): digest(p) for p in sorted(upstream.rglob('*.py'))})
    args.output.mkdir(parents=True, exist_ok=True)
    prior_config = args.output/'preparation-config.json'
    if prior_config.exists() and json.loads(prior_config.read_text())['identity'] != identity:
        raise ValueError('Existing cache has different encoder, preprocessing or source identity')
    save_json(args.output/'preparation-config.json', {'identity': identity, 'scene_split': splits,
        'all_archives': [str(a) for a in archives], 'command': sys.argv,
        'created_at': datetime.now(timezone.utc).isoformat()})
    model = None
    scenes = []
    for archive in archives[:args.scene_limit or len(archives)]:
        scene = archive.name.removesuffix('.tar.gz')
        record_path = args.output/'scene-records'/f'{scene}.json'
        if record_path.exists():
            result = json.loads(record_path.read_text())
            if result['identity'] != identity or result['source_bytes'] != archive.stat().st_size:
                raise ValueError(f'Resume identity mismatch: {scene}')
            for r in result['episodes']:
                folder = args.output/r['path']
                if digest(folder/'rgb_features.npy') != r['features_sha256'] or digest(folder/'poses.npy') != r['poses_sha256']:
                    raise ValueError(f'Resume cache hash mismatch: {folder}')
        else:
            if shutil.disk_usage(args.output).free < 35 * 1024**3:
                raise RuntimeError('Less than 35 GiB free; stopping before disk fills')
            if model is None:
                model = rgb_encoder(args.weights, args.device)
            result = prepare_scene(archive, args.output, splits[scene], model, args.device,
                                   args.batch_size, args.rgb_grid, identity)
        scenes.append(result)
        print(json.dumps({'completed_scenes': len(scenes), 'planned_scenes': len(archives),
            'scene': scene, 'windows': sum(len(r['starts']) for r in result['episodes']),
            'decoded': result['decoded'], 'scene_seconds': result['seconds']}), flush=True)
    episodes = [r for scene in scenes for r in scene['episodes']]
    coverage = {}
    for split in ('train', 'val'):
        rows = [r for r in episodes if r['split'] == split and r['starts']]
        coverage[split] = {'windows': sum(len(r['starts']) for r in rows),
            'scenes': len({r['scene'] for r in rows}), 'camera_episodes': len(rows),
            'episodes': len({(r['scene'], r['episode']) for r in rows})}
    manifest = {'identity': identity, 'scene_split': splits, 'coverage': coverage,
        'episodes': episodes, 'scenes_processed': len(scenes), 'scenes_available': len(archives),
        'all_cached_scenes': len(scenes) == len(archives),
        'scope': 'InternData-N1 VLN-CE/R2R; all five camera settings independently, no-goal, action-index horizon',
        'scene_sources': [{k: s[k] for k in ('scene', 'source_sha256', 'source_bytes', 'decode_errors', 'rejected_windows')} for s in scenes]}
    reference = json.loads((args.reference_data/'manifest.json').read_text())
    original = {r['path']: r for r in reference['episodes']}
    for r in episodes:
        old = original[r['path']]
        for key in ('starts', 'split', 'frames', 'poses_sha256', 'depth_tree_sha256'):
            if r[key] != old[key]:
                raise ValueError(f'Fair-comparison contract differs: {r["path"]} {key}')
    source_hashes = {s['scene']: s['source_sha256'] for s in reference['scene_sources']}
    if any(s['source_sha256'] != source_hashes[s['scene']] for s in scenes):
        raise ValueError('Raw archive differs from reference run')
    manifest['paired_windows_verified'] = True
    save_json(args.output/'manifest.json', manifest)
    save_json(args.output/'preparation-progress.json', {'status': 'completed', 'coverage': coverage,
        'scenes_processed': len(scenes), 'scenes_available': len(archives)})
    print(json.dumps({'status': 'completed', 'coverage': coverage}), flush=True)


if __name__ == '__main__':
    main()
