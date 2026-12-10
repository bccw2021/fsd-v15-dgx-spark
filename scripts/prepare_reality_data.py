"""Extract all cached InternData RGB-D camera pairs without running the GPU."""
import argparse
from collections import Counter,OrderedDict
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.navdp_intern_data import CAMERAS, digest, save_json, scene_split
from scripts.prepare_navdp_intern import HashReader


def prepare(archive, root, split, features, height=48, width=64):
    scene = archive.name.removesuffix('.tar.gz')
    marker = root/'scene-records'/f'{scene}.json'
    if marker.exists():
        record = json.loads(marker.read_text())
        if record['height'] != height or record['width'] != width or record['split'] != split:
            raise ValueError('Existing visual data configuration mismatch')
        for path, expected in record['file_hashes'].items():
            if digest(root/path) != expected:
                raise ValueError(f'Derived visual data changed: {path}')
        return record
    stage = root/'staging'/scene
    if stage.exists():
        shutil.rmtree(stage)  # incomplete output belonging only to this preparer
    stage.mkdir(parents=True)
    records, arrays, rejected = {}, {}, Counter()
    opened=OrderedDict()
    def mapped(path):
        if path not in opened:opened[path]=np.lib.format.open_memmap(path,mode='r+')
        opened.move_to_end(path)
        while len(opened)>32:
            _,old=opened.popitem(last=False);old.flush();old._mmap.close()
        return opened[path]
    begin = time.monotonic()
    decoded_images = 0
    with open(archive, 'rb') as raw:
        hashed = HashReader(raw)
        with gzip.GzipFile(fileobj=hashed) as gz, tarfile.open(fileobj=gz, mode='r|') as tar:
            for member in tar:
                if not member.isfile():
                    continue
                name = Path(member.name)
                if name.suffix == '.parquet':
                    episode = int(name.stem.removeprefix('episode_'))
                    table = pq.read_table(io.BytesIO(tar.extractfile(member).read())).to_pydict()
                    n = len(table['timestamp'])
                    if set(table['episode_index']) != {episode} or not np.array_equal(table['frame_index'], np.arange(n)):
                        raise ValueError('Episode / frame identity mismatch')
                    times = np.asarray(table['timestamp'], np.float64)
                    if not np.isfinite(times).all() or not np.allclose(np.diff(times), 1/30, atol=1e-4):
                        raise ValueError('Recorded-step timestamps are not contiguous')
                    poses = np.stack([table[f'pose.{c}'] for c in CAMERAS], axis=1).astype(np.float64)
                    if poses.shape != (n, 5, 4, 4) or not np.isfinite(poses).all():
                        raise ValueError('Invalid camera poses')
                    if not np.allclose(poses[..., 3, :], [0, 0, 0, 1], atol=1e-5):
                        raise ValueError('Invalid homogeneous pose')
                    if not np.allclose(poses[..., :3, :3].swapaxes(-1, -2) @ poses[..., :3, :3], np.eye(3), atol=.003):
                        raise ValueError('Invalid rotation')
                    relative = np.linalg.inv(poses[:, :1]) @ poses
                    rig_error = float(np.max(np.abs(relative-relative[:1])))
                    if rig_error > .003:
                        raise ValueError('Camera settings do not form a fixed synchronized rig')
                    folder = stage/f'{episode:06d}'
                    folder.mkdir()
                    np.save(folder/'poses.npy', poses)
                    np.save(folder/'times.npy', times)
                    for camera in CAMERAS:
                        key = (episode, camera)
                        arrays[key]={'valid':np.zeros((n,2),bool)}
                        for modality,dtype,shape in [('rgb',np.uint8,(n,height,width,3)),('depth',np.uint16,(n,height,width))]:
                            path=folder/f'{camera}-{modality}.npy'
                            created=np.lib.format.open_memmap(path,mode='w+',dtype=dtype,shape=shape)
                            created.flush();created._mmap.close();arrays[key][modality]=path
                    records[episode] = {'episode': episode, 'frames': n, 'scene': scene, 'split': split,
                        'path': f'scenes/{scene}/{episode:06d}', 'rig_max_abs_error': rig_error}
                    continue
                match = re.fullmatch(r'observation.images.(rgb|depth).(.+)', name.parent.name)
                if not match or match[2] not in CAMERAS:
                    continue
                frame_match = re.fullmatch(r'episode_(\d+)_(\d+)\.(jpg|png)', name.name)
                if not frame_match:
                    continue
                episode, frame = int(frame_match[1]), int(frame_match[2])
                key = (episode, match[2])
                if key not in arrays or frame >= records[episode]['frames']:
                    raise ValueError('Image has no matching metadata row')
                try:
                    image = Image.open(io.BytesIO(tar.extractfile(member).read()))
                    if image.size != (640, 480):
                        raise ValueError(f'Unexpected native image size {image.size}')
                    depth = match[1] == 'depth'
                    image = image if depth else image.convert('RGB')
                    resized = np.asarray(image.resize((width, height), Image.Resampling.NEAREST if depth else Image.Resampling.BILINEAR))
                    mapped(arrays[key][match[1]])[frame] = resized
                    arrays[key]['valid'][frame, int(depth)] = True
                    decoded_images += 1
                except (OSError, ValueError) as error:
                    rejected[type(error).__name__] += 1
                if decoded_images and decoded_images % 2000 == 0:
                    save_json(root/'progress.json', {'status':'extracting','scene':scene,'seconds':time.monotonic()-begin})
            # Consume gzip trailer so CRC and the complete compressed-file hash are checked.
            while gz.read(8 << 20):
                pass
        while hashed.read(8 << 20):
            pass
        source_sha = hashed.hash.hexdigest()
    for array in opened.values():array.flush();array._mmap.close()
    opened.clear()
    parent = json.loads((features/'scene-records'/f'{scene}.json').read_text())
    if source_sha != parent['source_sha256']:
        raise ValueError('Raw archive differs from verified UVE archive')
    feature_records = {(x['episode'], x['camera']): x for x in parent['episodes']}
    for episode, record in records.items():
        folder = stage/f'{episode:06d}'
        valids = []
        record['features'] = {}
        for camera in CAMERAS:
            entry = arrays[(episode, camera)]
            valids.append(entry['valid'])
            feature = feature_records[(episode, camera)]
            path = features/feature['path']/'rgb_features.npy'
            if digest(path) != feature['features_sha256']:
                raise ValueError('UVE feature hash mismatch')
            if np.load(path, mmap_mode='r').shape != (record['frames'], 64, 384):
                raise ValueError('Unexpected UVE feature shape')
            record['features'][camera] = {'path':str(path), 'sha256':feature['features_sha256']}
        valid = np.stack(valids, 1)
        np.save(folder/'valid.npy', valid)
        # Five directed pairs per frame cover every source and every target setting.
        record['pair_frames'] = [np.flatnonzero(valid[:, c].all(-1) & valid[:, (c+1)%5, 0]).tolist() for c in range(5)]
    arrays.clear()
    target = root/'scenes'/scene
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError('Uncommitted target cache exists')
    os.replace(stage, target)
    files = {str(p.relative_to(root)):digest(p) for p in sorted(target.rglob('*.npy'))}
    record = {'scene':scene,'split':split,'height':height,'width':width,'source_sha256':source_sha,
              'source_bytes':archive.stat().st_size,'episodes':list(records.values()),'rejected':dict(rejected),
              'file_hashes':files,'seconds':time.monotonic()-begin}
    save_json(marker, record)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot', type=Path, required=True)
    p.add_argument('--features', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--scene-limit', type=int, default=0)
    p.add_argument('--wait-for-features', action='store_true')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    archives = sorted((args.snapshot/'vln_ce/traj_data/r2r').glob('*.tar.gz'), key=lambda a:a.stat().st_size)
    if len(archives) != 49:
        raise ValueError('Expected the 49 locally cached R2R scene archives')
    splits = scene_split([a.name.removesuffix('.tar.gz') for a in archives], 17)
    first = [next(a for a in archives if splits[a.name.removesuffix('.tar.gz')] == s) for s in ['train','val']]
    archives = first+[a for a in archives if a not in first]
    records = []
    for archive in archives[:args.scene_limit or len(archives)]:
        parent_record=args.features/'scene-records'/f"{archive.name.removesuffix('.tar.gz')}.json"
        while not parent_record.exists() and args.wait_for_features:
            status_path=args.features.parent/'pipeline-status.json'
            if status_path.exists() and json.loads(status_path.read_text()).get('status')=='failed':
                raise RuntimeError('Parent UVE preparation failed; preserving both experiments')
            save_json(args.output/'progress.json', {'status':'waiting_for_UVE_features','scene':archive.name,
                       'completed_scenes':len(records),'planned_scenes':49})
            time.sleep(30)
        if not parent_record.exists():raise FileNotFoundError(parent_record)
        if shutil.disk_usage(args.output).free < 60*1024**3:
            raise RuntimeError('Less than 60 GiB free; preserving existing experiments')
        records.append(prepare(archive,args.output,splits[archive.name.removesuffix('.tar.gz')],args.features))
        print(json.dumps({'completed_scenes':len(records),'planned_scenes':49}),flush=True)
    episodes = [e for r in records for e in r['episodes']]
    signatures = {}
    hashes = {p:v for r in records for p,v in r['file_hashes'].items()}
    for e in episodes:
        signature = hashlib.sha256(''.join(hashes[f"{e['path']}/{camera}-rgb.npy"] for camera in CAMERAS).encode()).hexdigest()
        e['visual_sequence_sha256'] = signature
        if signature in signatures:
            first = signatures[signature]
            if first['split'] != e['split']:
                raise ValueError('Identical RGB sequences cross training and validation splits')
            e['duplicate_of'] = first['path']
        else:
            signatures[signature] = e
    coverage = {}
    for split in ['train','val']:
        es = [e for e in episodes if e['split']==split]
        unique = [e for e in es if not e.get('duplicate_of')]
        coverage[split] = {'scenes':len({e['scene'] for e in unique}),'recorded_episodes':len(es),
            'unique_visual_episodes':len(unique),'duplicate_episodes_excluded':len(es)-len(unique),
            'raw_paired_frames':sum(len(a) for e in es for a in e['pair_frames']),
            'paired_frames':sum(len(a) for e in unique for a in e['pair_frames'])}
    save_json(args.output/'manifest.json', {'schema':1,'task':'same-recorded-step cross-view RGB generation',
        'all_cached_scenes':len(records)==49,'coverage':coverage,'episodes':episodes,'scene_split':splits,
        'snapshot':args.snapshot.name,'features':str(args.features),'image_hw':[48,64],
        'uve_identity':json.loads((args.features/'preparation-config.json').read_text())['identity'],
        'cameras':list(CAMERAS),'source_to_target':'camera index -> (index+1) mod 5',
        'depth_unit_m':.001,'timestamps':'nominal recorded action steps at 30 Hz, not measured physical playback time',
        'calibration':'79 degree HFOV from upstream config; requires separate photometric audit',
        'source_hashes':{r['scene']:r['source_sha256'] for r in records},'preparation_code_sha256':digest(__file__)})
    save_json(args.output/'progress.json', {'status':'completed','coverage':coverage,'all_cached_scenes':len(records)==49})


if __name__ == '__main__':
    main()
