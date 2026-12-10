"""CPU-only measurement on decoded, globally sampled camera views. No JPEG or MP4 inputs."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / ".deps/miniworld-cv"))
import cv2

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
VARIANTS = ("original", "cache", "velocity", "dense", "all")
FILES = ("rgb.npy", "poses.npy", "K.npy")
METHOD = {
    "scope": "只用全局取帧后的无损 RGB。相邻帧配对，当前帧从 1 到 60。各项按可测帧等权平均。null 为未测。",
    "flow": "OpenCV DIS FAST 正反向。将当前像素反查到前帧，再沿正向返回。落点未出界且往返误差 ≤ 1 + 0.05 × 反向位移才计为有效。单位为像素。",
    "coverage": "有效像素占整帧的比例。fb_px 为所有未出界像素的平均往返误差。motion_px 为有效像素位移长度中位数，dx_px 为向前的水平位移中位数。单位为像素/帧。",
    "warp_mae": "有效区域当前 RGB 与反查前帧 RGB 的三通道绝对差均值。色阶 0 至 255。common 为该版与原版的有效像素交集，各自按自身光流对齐。baseline_common 是原版在相同区域的值。",
    "geometry": "lk 为独立双向角点跟踪。至少 12 个有效点才统计。lk_yaw_deg 为相邻帧水平视线角差中位数，向右转为正。lk_rotation_px 为角点相对请求纯旋转的残差中位数。lk_nonrigid_px 为角点相对拟合单应矩阵的残差中位数。fold_rate 表示图内光流局部面积翻转的占比。",
    "direction": "lk_same_direction 是相邻帧角点水平视线角差中位数与请求转角同号的帧对比例。原地摇镜可比较。环绕时平移视差会影响结果。lk_abs_yaw_deg 为角差中位数绝对值。只统计有足够角点且请求转角非零的帧对。",
    "new": "从当前帧按 K R0ᵀ Rt K⁻¹ 反投到第 0 帧。超出原画幅的方向记为新区域。新区域按当前目标帧统计。环绕时只近似无穷远背景，未计平移视差或真实遮挡。new_coverage 和 common_new_coverage 分母均为新区域像素数。",
    "detail": "gradient 为灰度 Sobel 梯度幅值均值，单位为色阶/像素。edge_warp_mae 为对齐前帧与本帧梯度向量之差的平均长度。它反映边缘不稳定风险，不能单独判定重影。",
    "grid": "高通灰度残差按 16 × 16 网格折叠。grid 为去除独立噪声期望后、固定相位重复纹理的均方根，单位为色阶。至少 8 个完整格。真实重复纹理也会产生响应。",
    "limitations": "光流、角点和周期纹理都是图像诊断。亮度变化、平移视差、运动物体和失纹理会影响结果。没有独立虚拟相机实拍，不以画面静止或更模糊带来的低残差认定改进。",
}


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate(rgb, poses, K):
    if rgb.ndim != 4 or rgb.dtype != np.uint8 or rgb.shape[0] != 61 or rgb.shape[-1] != 3:
        raise ValueError("Expected 61 uint8 RGB frames")
    if min(rgb.shape[1:3]) < 64:
        raise ValueError("Flow measurement requires images of at least 64 pixels on both axes")
    if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0 or not np.allclose(K[2], (0, 0, 1)):
        raise ValueError("K must be a pixel-space camera intrinsic matrix")
    if poses.shape != (61, 4, 4) or not np.isfinite(poses).all() or not np.allclose(poses[:, 3], (0, 0, 0, 1)):
        raise ValueError("Expected 61 finite c2w matrices")
    rot = poses[:, :3, :3]
    if not np.allclose(np.linalg.det(rot), 1, atol=2e-5) or not np.allclose(rot.swapaxes(1, 2) @ rot, np.eye(3), atol=2e-5):
        raise ValueError("Invalid c2w rotations")


def ratio(n, d):
    return float(n / d) if d else None


def avg(values, mask):
    return float(cv2.mean(values, np.ascontiguousarray(mask, dtype=np.uint8))[0]) if np.any(mask) else None


def xy_grid(h, w):
    y, x = np.indices((h, w), dtype=np.float32)
    return np.dstack([x, y])


def new_region(xy, K, start, current):
    # Every pixel center is integral. Image boundaries are half a pixel outside the extreme centers.
    h, w = xy.shape[:2]
    homography = K @ start[:3, :3].T @ current[:3, :3] @ np.linalg.inv(K)
    uv = cv2.perspectiveTransform(xy, homography)
    depth = homography[2, 0] * xy[..., 0] + homography[2, 1] * xy[..., 1] + homography[2, 2]
    return ((depth <= 0) | (uv[..., 0] < -.5) | (uv[..., 0] >= w - .5)
            | (uv[..., 1] < -.5) | (uv[..., 1] >= h - .5))


def grid_score(gray, mask=None):
    """RMS in the coherent 16-pixel phase component. Correct for finite sample noise."""
    h, w = (n // 16 for n in gray.shape)
    hp = gray.astype(np.float32)
    hp -= cv2.GaussianBlur(hp, (7, 7), 1.2)
    def blocks(x):
        return x[:h*16, :w*16].reshape(h, 16, w, 16).transpose(0, 2, 1, 3).reshape(-1, 256)
    samples = blocks(hp)
    if mask is not None:
        samples = samples[blocks(mask).all(axis=1)]
    n = len(samples)
    if n < 8:
        return None
    samples -= samples.mean(axis=1, keepdims=True)
    phase_energy = np.mean(samples.mean(axis=0, dtype=np.float64)**2)
    all_energy = np.mean(samples**2, dtype=np.float64)
    return float(np.sqrt(max(0., (n * phase_energy - all_energy) / (n - 1))))


def gray_grad(gray):
    return np.dstack([cv2.Sobel(gray, cv2.CV_32F, i, 1-i, scale=1/8) for i in (1, 0)])


def norm(v):
    return cv2.magnitude(np.ascontiguousarray(v[..., 0]), np.ascontiguousarray(v[..., 1]))


def corner_geometry(a, b, K, prev, now):
    """Independent bidirectional Lucas-Kanade checks. No request or dense flow initializes it."""
    out = dict(lk_attempts=0, lk_points=0, lk_inliers=0, lk_yaw_deg=None,
               lk_rotation_px=None, lk_nonrigid_px=None, lk_yaw_error_deg=None)
    rel = prev[:3, :3].T @ now[:3, :3]
    yaw = float(np.degrees(np.arctan2(rel[0, 2], rel[2, 2])))
    out["requested_yaw_deg"] = yaw
    pts = cv2.goodFeaturesToTrack(a, maxCorners=400, qualityLevel=.01, minDistance=5, blockSize=5)
    if pts is None:
        return out
    out["lk_attempts"] = len(pts)
    new, s1, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None, winSize=(19, 19), maxLevel=3)
    back, s2, _ = cv2.calcOpticalFlowPyrLK(b, a, new, None, winSize=(19, 19), maxLevel=3)
    p, q = pts[:, 0], new[:, 0]
    use = (s1[:, 0] != 0) & (s2[:, 0] != 0) & (np.linalg.norm(back[:, 0] - p, axis=1) <= 1)
    use &= (q[:, 0] >= 0) & (q[:, 0] <= a.shape[1] - 1) & (q[:, 1] >= 0) & (q[:, 1] <= a.shape[0] - 1)
    p, q = p[use], q[use]
    out["lk_points"] = len(p)
    if len(p) < 12:
        return out
    expected = cv2.perspectiveTransform(p[:, None], K @ rel.T @ np.linalg.inv(K))[:, 0]
    ax = lambda x: np.arctan((x[:, 0] - K[0, 2]) / K[0, 0])
    angles = np.degrees(ax(p) - ax(q))
    out.update(lk_rotation_px=float(np.median(np.linalg.norm(q - expected, axis=1))),
               lk_yaw_deg=float(np.median(angles)), lk_yaw_error_deg=float(np.median(np.abs(angles - yaw))))
    H, inliers = cv2.findHomography(p, q, cv2.RANSAC, 2.0, maxIters=1000, confidence=.99)
    if H is not None:
        out["lk_inliers"] = int(inliers.sum())
        if out["lk_inliers"] >= 8:
            predicted = cv2.perspectiveTransform(p[:, None], H)[:, 0]
            out["lk_nonrigid_px"] = float(np.median(np.linalg.norm(q - predicted, axis=1)))
    return out


def flow_stats(prev, now, xy, forward, backward, region):
    """Backward lookup keeps the error and visibility masks in the current image plane."""
    h, w = region.shape
    coord = xy + backward
    valid = ((coord[..., 0] >= 0) & (coord[..., 0] <= w - 1)
             & (coord[..., 1] >= 0) & (coord[..., 1] <= h - 1))
    def warp(arr):
        return cv2.remap(arr, coord, None, cv2.INTER_LINEAR)
    cycle = norm(backward + warp(forward))
    length = norm(backward)
    keep = valid & (cycle <= 1 + .05 * length)
    rgb_err = cv2.absdiff(now, warp(prev)).mean(axis=2, dtype=np.float32)
    g0 = gray_grad(cv2.cvtColor(prev, cv2.COLOR_RGB2GRAY))
    gray = cv2.cvtColor(now, cv2.COLOR_RGB2GRAY)
    grad = gray_grad(gray)
    grad_err, strength = norm(grad - warp(g0)), norm(grad)
    # Central differences of the map (x, y) -> (x + u, y + v), with image borders excluded.
    ux = cv2.Sobel(backward, cv2.CV_32F, 1, 0, scale=1/8)
    uy = cv2.Sobel(backward, cv2.CV_32F, 0, 1, scale=1/8)
    jac = (1 + ux[..., 0]) * (1 + uy[..., 1]) - ux[..., 1] * uy[..., 0]
    inner = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    sub = keep & region
    count = int(keep.sum())
    row = dict(in_bounds=float(valid.mean()), coverage=float(keep.mean()), pixels=count,
               fb_px=avg(cycle, valid), warp_mae=avg(rgb_err, keep),
               motion_px=float(np.median(length[keep])) if count else None,
               dx_px=-float(np.median(backward[..., 0][keep])) if count else None,
               edge_warp_mae=avg(grad_err, keep), gradient=float(strength.mean(dtype=np.float64)),
               fold_rate=avg((jac <= 0).astype(np.uint8), inner),
               new_fraction=float(region.mean()), new_pixels=int(region.sum()), new_valid=int(sub.sum()),
               new_coverage=ratio(sub.sum(), region.sum()), new_warp_mae=avg(rgb_err, sub),
               new_edge_warp_mae=avg(grad_err, sub), new_gradient=avg(strength, region),
               grid=grid_score(gray), new_grid=grid_score(gray, region))
    return row, keep, rgb_err


def summarize(rows):
    values, counts = {}, {}
    for key in rows[0]:
        if key == "i":
            continue
        entries = [r[key] for r in rows if r[key] is not None]
        counts[key] = len(entries)
        values[key] = float(np.mean(entries)) if entries else None
    return values, counts


def measure(rgb, poses, K, baseline=None, *, store=False):
    validate(rgb, poses, K)
    xy = xy_grid(*rgb.shape[1:3])
    records, ref = [], []
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    for i in range(1, len(rgb)):
        a, b = rgb[i-1], rgb[i]
        g0, g1 = (cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (a, b))
        forward = flow.calc(g0, g1, None)
        backward = flow.calc(g1, g0, None)
        region = new_region(xy, K, poses[0], poses[i])
        row, keep, err = flow_stats(a, b, xy, forward, backward, region)
        row.update(corner_geometry(g0, g1, K, poses[i-1], poses[i]))
        usable = row["lk_yaw_deg"] is not None and abs(row["requested_yaw_deg"]) > 1e-8
        row["lk_same_direction"] = int(row["requested_yaw_deg"] * row["lk_yaw_deg"] > 0) if usable else None
        row["lk_abs_yaw_deg"] = abs(row["lk_yaw_deg"]) if usable else None
        row["i"] = i
        if store:
            ref.append((keep, err))
        bk, be = baseline[i-1] if baseline is not None else (keep, err)
        common = bk & keep
        for prefix, mask in (("", np.ones_like(region)), ("new_", region)):
            overlap = mask & common
            row["common_" + prefix + "coverage"] = ratio(overlap.sum(), mask.sum())
            row["common_" + prefix + "warp_mae"] = avg(err, overlap)
            row["baseline_common_" + prefix + "warp_mae"] = avg(be, overlap)
        records.append(row)
    summary, valid = summarize(records)
    return dict(rows=records, summary=summary, valid=valid), ref


def one_case(args):
    case, answers, old = args
    baseline, result = None, {}
    source = {}
    for name in answers:
        folder = case / name
        source[name] = {p: sha(folder / p) for p in FILES}
    if old and set(source) == set(old) and all(old[a].get("sha256") == sig for a, sig in source.items()):
        return case.name, old
    if "original" not in source:
        raise ValueError(f"Missing original for {case.name}. Cross-version comparison needs a baseline.")
    for name in answers:
        folder = case / name
        rgb, poses, K = [np.load(folder / p, mmap_mode="r", allow_pickle=False) for p in FILES]
        if name == "original":
            ref_size, ref_K, ref_poses = rgb.shape, K.copy(), poses.copy()
        elif rgb.shape != ref_size or not np.array_equal(K, ref_K) or not np.array_equal(poses, ref_poses):
            raise ValueError(f"Unmatched pose, resolution or focal length in {folder}")
        rec, cache = measure(rgb, poses, K, baseline, store=name == "original")
        if name == "original":
            baseline = cache
        rec["sha256"] = source[name]
        rec["translated"] = bool(np.ptp(poses[:, :3, 3], axis=0).max() > 1e-8)
        result[name] = rec
        print(case.name, name, "60 pairs", "warp", rec["summary"]["warp_mae"], flush=True)
    return case.name, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--check", action="store_true", help="recompute every available case, no writes")
    args = parser.parse_args()
    target = args.root / "quality.json"
    previous = json.loads(target.read_text()) if target.is_file() else {}
    header = dict(method=METHOD, source=sha(__file__), cv2=cv2.__version__, numpy=np.__version__)
    reuse = not args.check and all(previous.get(key) == value for key, value in header.items())
    tasks = []
    for folder in sorted(args.root.iterdir()):
        if not folder.is_dir():
            continue
        names = [k for k in VARIANTS if all((folder / k / p).is_file() for p in FILES)]
        if "original" in names:
            tasks.append((folder, names, previous.get("cases", {}).get(folder.name) if reuse else None))
    if not tasks:
        raise SystemExit("No complete original clip found.")
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        cases = dict(ex.map(one_case, tasks))
    output = dict(**header, cases=cases)
    if args.check:
        if output != previous:
            raise ValueError("Recomputed metrics differ from quality.json")
    else:
        temp = target.with_suffix(f".{os.getpid()}.tmp")
        temp.write_text(json.dumps(output, allow_nan=False, ensure_ascii=False, indent=2) + "\n")
        temp.replace(target)
    print("verified" if args.check else "saved", target, len(cases), "cases")


if __name__ == "__main__":
    main()
