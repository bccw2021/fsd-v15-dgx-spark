"""Compare the main result of a paired run with a separate primary-only process."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read(directory):
    with np.load(directory/'predictions.npz', allow_pickle=False) as data:
        return {name:data[name] for name in data.files}, json.loads((directory/'prediction.json').read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('paired', type=Path)
    p.add_argument('primary_only', type=Path)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    paired, ref = read(args.paired)
    single, actual = read(args.primary_only)
    future = paired['prediction'][1:]
    if future.shape != (8,256,448,3) or future.dtype != np.uint8:
        raise ValueError('Invalid saved future RGB')
    checks = {
        'primary_only_file_contains_no_reference': 'teacher' not in single and 'control' not in actual and 'teacher' in paired,
        'identical_raw_observation': np.array_equal(paired['anchor_rgb'], single['anchor_rgb']),
        'identical_future_pixels': np.array_equal(future, single['prediction'][1:]),
        'identical_reconstructed_anchor_pixels': np.array_equal(paired['prediction'][0], single['prediction'][0]),
        'identical_driver_candidates': ref['driver']['trajectories'] == actual['driver']['trajectories'],
        'identical_driver_scores': ref['driver']['scores'] == actual['driver']['scores'],
        'identical_selected_driver': ref['driver']['selected'] == actual['driver']['selected'],
        'identical_feature_content': ref['shared_feature_trace']['anchor_sha256'] == actual['shared_feature_trace']['anchor_sha256'],
        'no_wan_rgb_primary_calls': all(d['shared_feature_trace']['wan_rgb_encoder_calls_primary'] == 0 for d in (ref,actual)),
    }
    for key in ('clip','source_video_sha256','weight_sha256','history_frame_indices','anchor_frame_index',
                'anchor_timestamp_s','seed','noise_sha256','condition_sha256','predicted_seed_sha256','code_sha256'):
        checks[f'identical_{key}'] = ref[key] == actual[key]
    result = dict(paired=str(args.paired), primary_only=str(args.primary_only), checks=checks,
                  future_rgb_bytes=future.nbytes, future_sha256=hashlib.sha256(future.tobytes()).hexdigest(),
                  mismatched_future_channels=int(np.count_nonzero(future!=single['prediction'][1:])))
    if args.output:
        with args.output.open('x') as file:
            json.dump(result, file, indent=2)
            file.write('\n')
    print(json.dumps(result, indent=2))
    if not all(checks.values()):
        raise SystemExit('Replay checks failed')


if __name__ == '__main__':
    main()
