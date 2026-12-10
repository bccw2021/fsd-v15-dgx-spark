"""从 V1 中一个失败窗口的无损 RGB 和原始融合位姿独立复算。"""
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def require_close(actual, recorded, tolerance):
    if not np.allclose(actual, recorded, atol=tolerance, rtol=0):
        raise ValueError(f'复算与记录不一致。允许绝对差 {tolerance}')


def main():
    folder = Path(__file__).resolve().parent / 'e00001-s000019'
    archive = folder.parents[2]
    scored = read(folder / 'evaluations.json')
    pred = read(folder / 'predictions.json')
    with np.load(folder / 'raw-predictions.npz') as output, np.load(folder / 'references.npz') as ref:
        # 输入第 0 帧单独留出。误差用整数差计算，避免 uint8 的减法回绕。
        diff = output['prediction'][1:].astype(np.int32) - ref['truth'].astype(np.int32)
        mse = np.mean(diff**2, axis=(1, 2, 3), dtype=np.float64)
        psnr = 10 * np.log10(255**2 / mse)
        expected = [f['metrics']['model']['psnr_db'] for f in scored['frames']]
        require_close(psnr, expected, 1e-5)
    traj = scored['trajectory']
    ref = traj['reference']
    data = archive / 'data/hub' / ref['source_directory'].split('/cache/', 1)[1]
    for name, digest in ref['raw_sha256'].items():
        if hashlib.sha256((data / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'原始文件校验失败 {name}')
    p = np.load(data / 'global_pose/frame_positions')
    q = np.load(data / 'global_pose/frame_orientations')[scored['anchor_frame_index']]
    w, x, y, z = q / np.linalg.norm(q)
    inverse_vector = np.array([-x, -y, -z])
    delta = p[ref['future_frame_indices']] - p[scored['anchor_frame_index']]
    # 用共轭四元数的两次向量叉乘实现逆旋转。评分器使用旋转矩阵。
    first = 2 * np.cross(inverse_vector, delta)
    local = delta + w * first + np.cross(inverse_vector, first)
    xy = local[:, :2] * [1., -1.]
    require_close(xy, traj['reference_xy_m'], 1e-8)
    i = int(np.argmax(pred['driver']['scores']))
    if i != traj['selected']:
        raise ValueError('首选索引不一致')
    error = np.linalg.norm(np.asarray(pred['driver']['trajectories'][i]) - xy, axis=1)
    require_close([error.mean(),error[-1]], [traj['top1_ADE_m'],traj['top1_FDE_m']], 1e-8)
    print(json.dumps({'window': scored['id'], 'max_psnr_difference_db': float(max(abs(psnr-expected))),
                      'max_xy_difference_m': float(abs(xy-traj['reference_xy_m']).max()),
                      'ADE_m':float(error.mean()),'FDE_m':float(error[-1])}, indent=2))


if __name__ == '__main__':
    main()
