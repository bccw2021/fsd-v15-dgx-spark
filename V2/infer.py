"""Run the shared V2 model from raw observations. Offline scoring is a separate command."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch

from .model import ROOT, DEPTH_DIR, BASE, VAE, MOTION, SharedModel, history_groups
from .seed_mapper import DEFAULT_WEIGHTS
from .shared_driver import CALIBRATION
from miniworld_online_source import CLIPS, RoadReplay
from miniworld_runtime import environment, sha256


def write_json(file, data):
    file.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def load_past(clip, anchor, snapshot=None):
    groups = history_groups(anchor)
    needed = {i for group in groups for i in group}
    with RoadReplay(clip, snapshot=snapshot) as replay:
        metadata = replay.metadata.copy()
        rows = {}
        for row in replay:
            idx = row['frame_index']
            if idx in needed:
                rows[idx] = {key:row[key] for key in ('rgb','intrinsic','frame_index','timestamp_s','speed_mps',
                                                    'speed_timestamp_s','route','clip')}
            if idx >= anchor:
                break
    if set(rows) != needed:
        raise ValueError(f'Missing past frames at cutoff {anchor}: {sorted(needed-set(rows))}')
    return rows, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--clip', choices=(*CLIPS,'both'), default='both')
    parser.add_argument('--anchors', type=int, nargs='+', default=[80,480])
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--snapshot', type=Path)
    parser.add_argument('--with-reference', action='store_true', help='After primary, compare the observed Wan RGB seed')
    args = parser.parse_args()
    clips = list(CLIPS) if args.clip == 'both' else [args.clip]
    dirs = [(c,a,args.run/f'{c}-{a:06d}') for c in clips for a in args.anchors]
    if len(set(args.anchors)) != len(args.anchors) or not 0 <= args.seed < 2**63:
        parser.error('Invalid anchors or seed')
    for _, a, directory in dirs:
        history_groups(a)
        if directory.exists():
            parser.error(f'Output exists, choose a fresh run path: {directory}')
    args.run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    model = SharedModel()
    sources = [DEPTH_DIR/'model.safetensors', BASE, VAE, MOTION, DEFAULT_WEIGHTS, CALIBRATION,
               ROOT/'V1/weights/driver/last.pt']
    weights = {str(p.relative_to(ROOT)):sha256(p) for p in sources}
    code = {str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__).resolve(), *[Path(__file__).with_name(name)
            for name in ('model.py','shared_driver.py','seed_mapper.py')]]}
    for clip, anchor, directory in dirs:
        rows, src = load_past(clip, anchor, args.snapshot)
        arrays, record = model.predict(rows, anchor, args.seed, args.with_reference)
        groups = history_groups(anchor)
        record.update(schema='v2-shared-flow-window-v1', clip=clip, route=src['route'],
                      recording_day=src['recording_day'], anchor_frame_index=anchor,
                      anchor_timestamp_s=rows[anchor]['timestamp_s'], source_directory=src['source_directory'],
                      source_video_sha256=src['video_sha256_from_export_manifest'], snapshot_revision=src['snapshot_revision'],
                      history_frame_indices=sorted(rows), video_history_frame_indices=groups[-1],
                      driver_history_frame_indices=[g[-1] for g in groups], encoder_history_groups=groups,
                      environment=environment(), weight_sha256=weights, code_sha256=code)
        stage = Path(tempfile.mkdtemp(dir=args.run, prefix='.v2-staging-'))
        try:
            np.savez_compressed(stage/'predictions.npz', **arrays)
            record['lossless_predictions_sha256'] = sha256(stage/'predictions.npz')
            write_json(stage/'prediction.json', record)
            stage.rename(directory)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
        print(f'Saved {directory} ({record["primary_compute_seconds"]:.2f} s primary)', flush=True)


if __name__ == '__main__':
    main()
