"""Recheck the restored GPU output and paired image/trajectory metrics without a GPU."""
from pathlib import Path
import json
import numpy as np

root = Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_text())

def main():
    observed = read(root / 'archive-smoke/latest.json')
    original = read(root / 'predictions/e00001-s000001.json')
    for key in ['route', 'frame_index', 'source_timestamp_s', 'input_history_timestamps_s']:
        if observed[key] != original[key]:
            raise ValueError(f'Prediction comparison anchor mismatch: {key}')
    comparisons = {}
    with np.load(root / 'archive-smoke' / Path(observed['raw_file']).name) as new, np.load(root / original['raw_file']) as old:
        for key in ['prediction', 'anchor_rgb', 'history_rgb', 'driver_history_rgb']:
            comparisons[key] = bool(np.array_equal(new[key], old[key]))
    for key in ['trajectories', 'scores', 'selected']:
        comparisons[key] = bool(np.array_equal(observed['driver'][key], original['driver'][key]))
    if not all(comparisons.values()):
        raise ValueError(comparisons)
    checked = []
    for entry in read(root / 'independent-audit-final.json')['windows']:
        name = entry['id']
        record = read(root / 'evaluations' / (name + '.json'))
        with np.load(root / 'references' / (name + '.npz')) as ref, np.load(root / 'raw-predictions' / (name + '.npz')) as pred:
            errors = (pred['prediction'][1:].astype(np.float64) - ref['truth']) / 255
            mses = np.mean(errors ** 2, axis=(1, 2, 3))
            psnr = np.mean(-10 * np.log10(np.maximum(mses, 1e-12)))
        traj = record['trajectory']
        candidate = read(root / 'predictions' / (name + '.json'))['driver']
        index = int(np.argmax(candidate['scores']))
        if index != candidate['selected']:
            raise ValueError(f'Top-1 differs: {name}')
        distances = np.linalg.norm(np.array(candidate['trajectories'][index]) - traj['reference_xy_m'], axis=1)
        if abs(psnr - record['video']['model']['psnr_db']) > 1e-5 or not np.allclose(
            [distances.mean(), distances[-1]], [traj['top1_ADE_m'], traj['top1_FDE_m']], rtol=0, atol=1e-8):
            raise ValueError(f'Score mismatch: {name}')
        checked.append(dict(id=name, psnr_db=psnr, top1_ADE_m=distances.mean(), top1_FDE_m=distances[-1]))
    print(json.dumps(dict(replay_equal=comparisons, same_route=observed['route'], same_source_frame=observed['frame_index'],
                          archived_score_cross_checks=checked), indent=2))
if __name__ == '__main__':
    main()
