"""One intervention on the original MiniWorld UVE adapter, holding the V2 seed and noise fixed."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .model import SharedModel, build_condition, history_groups, validate_history, fingerprint
from .infer import load_past


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a fresh output file')
    ref = json.loads((args.reference/'prediction.json').read_text())
    with np.load(args.reference/'predictions.npz') as arrays:
        expected = arrays['prediction']
    model = SharedModel()
    anchor = ref['anchor_frame_index']
    rows, _ = load_past(ref['clip'], anchor)
    groups = history_groups(anchor)
    validate_history(groups, rows)
    feature = model.encoder.encode_group([rows[i] for i in groups[-1]])
    start = model.mapper(feature)
    cond = build_condition(feature, rows[anchor])
    noise = torch.randn((1,48,3,16,28), device='cuda', generator=torch.Generator(device='cuda').manual_seed(ref['seed']))
    for tensor, digest in ((feature,ref['shared_feature_trace']['anchor_sha256']), (start,ref['predicted_seed_sha256']),
                           (cond,ref['condition_sha256']), (noise,ref['noise_sha256'])):
        if fingerprint(tensor) != digest:
            raise RuntimeError('Control inputs disagree with the fixed run')
    control, _ = model.generate(start, cond, noise)
    if not np.array_equal(control, expected):
        raise RuntimeError('Unmodified run differs from saved predictions')
    # Keep F in the packed condition and only switch its validity flag to zero.
    # UVEConditioner multiplies its entire output by mask support after projection.
    removed = cond.clone()
    removed[:,:,-1].zero_()
    without, _ = model.generate(start, removed, noise)
    delta = abs(without[1:].astype(np.int16) - control[1:].astype(np.int16))
    if not delta.any():
        raise RuntimeError('Removing visual modulation did not change any future output pixel')
    stats = dict(clip=ref['clip'], anchor_frame_index=anchor, reference=str(args.reference),
                 scope='one development window; causal dependence only', seed=ref['seed'],
                 change='final UVE validity mask 1 -> 0; adapter contribution zero',
                 same_anchor_reconstruction=bool(np.array_equal(without[0], control[0])),
                 original_future_sha256=hashlib.sha256(control[1:].tobytes()).hexdigest(),
                 masked_future_sha256=hashlib.sha256(without[1:].tobytes()).hexdigest(),
                 seed_sha256=fingerprint(start), noise_sha256=fingerprint(noise), intact_rgb_equals_archived=True,
                 different_future_rgb_pixels=int(np.count_nonzero(np.any(delta, axis=-1))),
                 total_future_rgb_pixels=int(np.prod(delta.shape[:-1])),
                 mean_absolute_rgb_level_change_by_frame=delta.mean(axis=(1,2,3)).tolist(),
                 units='absolute difference of decoded uint8 channels on 0 to 255 scale')
    with args.out.open('x') as file:
        json.dump(stats, file, indent=2, allow_nan=False)
        file.write('\n')
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
