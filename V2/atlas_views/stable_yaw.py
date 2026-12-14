"""Causal heading for the 0.8 s driver-controlled camera. No label access."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / ".deps/miniworld-cv"))
import cv2

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)


def _track_pair(a, b, K, dt):
    """Estimate horizontal angular motion near the principal ray, in deg/s.

    Opposite-side tracks cancel first-order radial flow. Median intercepts
    reject a minority of tracks on moving objects. This is not odometry.
    """
    f, cx, cy = K[0, 0], K[0, 2], K[1, 2]
    mask = np.zeros_like(a)
    # Prefer distant texture and avoid the hood, road surface and frame edges.
    mask[16:round(cy + .08 * f), 24:-24] = 255
    points = cv2.goodFeaturesToTrack(a, 240, .006, 7, mask=mask, blockSize=5)
    if points is None or len(points) < 12:
        return None
    options = dict(winSize=(21, 21), maxLevel=3)
    target, ok, err = cv2.calcOpticalFlowPyrLK(a, b, points, None, **options)
    back, alive, _ = cv2.calcOpticalFlowPyrLK(b, a, target, None, **options)
    p, q = points[:, 0], target[:, 0]
    keep = ((ok * alive).ravel().astype(bool) & (err.ravel() < 25)
            & (np.linalg.norm(back[:, 0] - p, axis=1) < .75)
            & (q[:, 0] >= 4) & (q[:, 0] < a.shape[1]-4)
            & (q[:, 1] >= 4) & (q[:, 1] < a.shape[0]-4))
    x = (p[keep, 0].astype(float)-cx)/f
    other = (q[keep, 0].astype(float)-cx)/f
    rate = np.degrees(np.arctan(x)-np.arctan(other))/dt
    left, right = x < -.02, x > .02
    if min(left.sum(), right.sum()) < 6:
        return None
    xl, xr = x[left, None], x[right]
    intercepts = (xr*rate[left, None] - xl*rate[right]) / (xr-xl)
    median = np.median(intercepts)
    return dict(rate_dps=float(median), mad_dps=float(np.median(abs(intercepts-median))),
                left=int(left.sum()), right=int(right.sum()), dt_s=float(dt))


def _visual(obs, pred):
    frames, ids, times, K = (np.asarray(obs[k]) for k in ('rgb', 'ids', 'times', 'K'))
    if (frames.shape != (16, 256, 448, 3) or frames.dtype != np.uint8
            or ids.shape != (16,) or times.shape != (16,) or K.shape != (3, 3)
            or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0
            or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
            or not np.array_equal(ids, pred['history_ids']) or ids[-1] != pred['cutoff_frame']
            or not np.array_equal(times[3::4], pred['history_timestamp_s'])
            or np.any(abs(np.diff(times)-np.diff(ids)*.05) > .035)):
        raise ValueError('朝向估算需要与驾驶截止时刻对齐的完整历史。')
    # The last two encoder groups cover the most recent 0.8 s, including
    # a 0.2 s gap. Use actual elapsed seconds, not a constant frame rate.
    gray = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in frames[-8:]]
    pairs = [_track_pair(a, b, K, dt)
             for a, b, dt in zip(gray, gray[1:], np.diff(times[-8:]))]
    good = [p for p in pairs if p and p['mad_dps'] < 4.]
    data = dict(history_ids=ids[-8:].tolist(), pairs=pairs, used=len(good),
                rate_dps=None, confidence=0.)
    if len(good) >= 4:
        rates = np.array([p['rate_dps'] for p in good])
        rate = np.median(rates)
        jitter = np.median(abs(rates-rate))
        scatter = np.median([p['mad_dps'] for p in good])
        # Smoothly reduce reliance on uncertain motion. Confidence is a
        # heuristic blend weight, not a calibrated probability.
        confidence = min(1., len(good)/6.) / (1.+(jitter/1.5)**2+(scatter/3.)**2)
        data.update(rate_dps=float(rate), jitter_dps=float(jitter), confidence=float(confidence))
    return data


def _curve(pred, speed):
    # For a constant-curvature path tangent to the forward axis at t=0,
    # -y = k * (x^2 + y^2)/2. Use four forecast knots, no future samples.
    paths = np.asarray(pred['trajectories'], dtype=float)[:, :4]
    x, y = paths[pred['selected']].T
    q = .5 * (x*x+y*y)
    k = float(-(q@y)/(q@q)) if np.all(x > 0) and q@q > 1e-8 else 0.
    signal = np.mean((k*q)**2)
    residual = np.mean((y+k*q)**2)
    spread = np.mean((paths[:, :, 1]-y)**2)
    # Regularize weak bends, disagreeing candidates and implausibly tight
    # curves. No cap on output yaw or on a supported visual turn.
    trust = signal/(signal+4.*(spread+residual)+.02**2)
    trust *= min(1., (.25/max(abs(k), 1e-8))**2)
    return dict(curvature_right_per_m=k, rate_dps=float(np.degrees(k*speed)),
                lateral_spread_m=float(np.sqrt(spread)), residual_m=float(np.sqrt(residual)),
                confidence=float(trust))


def orient(poses, camera, pred, obs, mode):
    """Change only the rotation block of the validated driver_poses result."""
    if mode not in ('driver_stable', 'driver_fixed'):
        raise ValueError('未知的朝向模式。')
    meta = dict(camera, heading_mode=mode, original_yaw_right_deg=camera['yaw_right_deg'])
    meta.pop('heading_held_by_interval')
    times = np.asarray(camera['times_s'])
    speed = camera['cutoff_speed_mps']
    rate = 0.
    if mode == 'driver_fixed':
        method = '离线对照。保留首选位置，朝向固定在截止时刻。'
    elif camera['stationary_hold'] or speed <= camera['stop_mps']:
        method = '停车时保持截止朝向。'
    else:
        visual = _visual(obs, pred)
        curve = _curve(pred, speed)
        w = visual['confidence']
        # Extrapolate sustained motion. For ambiguous or textureless input,
        # use only the supported part of the predicted bend, otherwise hold.
        rate = w * (visual['rate_dps'] or 0.) + (1.-w)*curve['confidence']*curve['rate_dps']
        meta.update(visual=visual, curve=curve)
        method = ('用最近 8 帧的画面运动估算转速，再结合首选轨迹前 2 秒的弯曲程度。'
                  if w else '历史画面跟踪不足。只保留轨迹支持的转动。')
    yaw = np.radians(times*rate)
    out = poses.copy()
    rot = out[:, :3, :3]
    rot[:, 0, 0] = rot[:, 2, 2] = np.cos(yaw)
    rot[:, 0, 2] = np.sin(yaw)
    rot[:, 2, 0] = -np.sin(yaw)
    rot[rot == 0.] = 0.
    meta.update(yaw_right_deg=(times*rate).tolist(), heading_method=method, yaw_rate_dps=rate)
    return out, meta
