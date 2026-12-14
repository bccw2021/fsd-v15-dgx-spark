"""Adapt the selected RoadNavDP prediction to the 0.8 s virtual camera.

Only the saved prediction and the observed cutoff speed are required. The
camera centre is in model units, relative to the cutoff camera. The heading
is an estimate from predicted positions. The driver has no attitude output.
"""
import numpy as np

from .geometry import UNITS_PER_METRE


# Match scripts/miniworld_live_driver.FRAME without importing the GPU stack.
FRAME = "current camera/device origin; x forward, y left; meters (not vehicle center)"
STOP_MPS = 0.1  # Same inclusive cutoff as evaluate_miniworld_postprocess.
HOLD_RADIUS_M = 0.5  # Camera-only jitter tolerance, not an accuracy claim.
MAX_SPEED_MPS = 70.0  # Same range as geometry.cutoff_speed.


def _numbers(data, key, shape):
    values = np.asarray(data.get(key))
    if (values.shape != shape or values.dtype.kind not in "iuf"
            or not np.isfinite(values).all()):
        raise ValueError(f"驾驶预测字段 {key} 缺失、维度错误或含无效数值。")
    return values.astype(np.float64, copy=False)


def driver_poses(driver, n=9):
    """Return OpenCV camera-to-world poses and an inspectable JSON record."""
    if not isinstance(n, (int, np.integer)) or n != 9:
        raise ValueError("驾驶首选相机只支持 0.8 秒、9 帧。")
    if not isinstance(driver, dict) or driver.get("frame") != FRAME:
        raise ValueError("驾驶轨迹必须以截止相机为原点，x 向前、y 向左，单位为米。")
    paths = _numbers(driver, "trajectories", (3, 8, 2))
    scores = _numbers(driver, "scores", (3,))
    horizons = _numbers(driver, "horizon_seconds", (8,))
    speeds = _numbers(driver, "history_speed_mps", (4,))
    if np.any(speeds < 0) or speeds[-1] > MAX_SPEED_MPS:
        raise ValueError("驾驶首选相机需要有效的历史车速。")
    if not np.array_equal(horizons, np.arange(1, 9) * 0.5):
        raise ValueError("驾驶预测时刻必须从 +0.5 秒到 +4 秒，间隔 0.5 秒。")
    selected = driver.get("selected")
    if (isinstance(selected, bool) or not isinstance(selected, (int, np.integer))
            or selected != scores.argmax()):
        raise ValueError("驾驶首选编号必须与模型得分最高的候选一致。")

    # Both bracketing knots are forecasts made at the cutoff, never observations.
    raw = paths[selected]
    knots = np.vstack((np.zeros(2), raw[:2]))
    knot_times = np.r_[0., horizons[:2]]
    times = np.arange(9) / 10.
    delta = np.diff(knots, axis=0)
    if np.any(np.hypot(*delta.T) > MAX_SPEED_MPS * 0.5):
        raise ValueError("首选轨迹前一秒的位移超出虚拟相机速度范围。")
    xy = np.column_stack([np.interp(times, knot_times, axis) for axis in knots.T])
    hold = bool(speeds[-1] <= STOP_MPS and np.hypot(*knots.T).max() <= HOLD_RADIUS_M)
    if hold:
        xy.fill(0.)

    # The chord of each interval approximates its tangent at the midpoint.
    # Heading is fixed at the cutoff. For a reverse or near-stationary
    # interval, position alone cannot identify forward attitude. Keep yaw.
    headings = [0.]
    held_heading = []
    for forward, left in delta:
        fixed = hold or forward <= STOP_MPS * 0.5
        held_heading.append(bool(fixed))
        headings.append(headings[-1] if fixed else np.arctan2(-left, forward))
    yaw = np.interp(times, [0., 0.25, 0.75], headings)

    # OpenCV uses right/down/forward. Positive yaw turns the optical axis
    # towards the right. Keep height, pitch and roll at their cutoff values.
    poses = np.tile(np.eye(4, dtype=np.float64), (9, 1, 1))
    poses[:, 0, 3] = -xy[:, 1] * UNITS_PER_METRE
    poses[:, 2, 3] = xy[:, 0] * UNITS_PER_METRE
    poses[:, 0, 0] = poses[:, 2, 2] = np.cos(yaw)
    poses[:, 0, 2] = np.sin(yaw)
    poses[:, 2, 0] = -np.sin(yaw)
    # Preserve the original identity pose byte for byte, including the sign of zero.
    poses[poses == 0.] = 0.
    meta = dict(
        selected=int(selected), raw_selected_xy_m=raw.tolist(),
        raw_times_s=horizons.tolist(), times_s=times.tolist(), xy_m=xy.tolist(),
        yaw_right_deg=np.degrees(yaw).tolist(), units_per_metre=UNITS_PER_METRE,
        stationary_hold=hold, cutoff_speed_mps=float(speeds[-1]),
        stop_mps=STOP_MPS, hold_radius_m=HOLD_RADIUS_M,
        heading_held_by_interval=held_heading,
        position_method="首选轨迹在 0、0.5、1 秒之间线性插值。停车且两个点都在容差内时固定机位。",
        heading_method="航向由两段位移在中点估算。起点为零，线性插值，末尾保持。前移不足或倒行时保持上次航向。",
        coordinates="相机原点，轨迹 x 前 y 左，右转角为正。OpenCV 相机到世界，平移为 (-y, 0, x) 乘尺度。",
    )
    return poses, meta
