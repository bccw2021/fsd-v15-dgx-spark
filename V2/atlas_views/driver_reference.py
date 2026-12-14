"""Host-side scoring of *frozen* 8782 predictions against recorded comma2k19 poses.

Offline replay only. Do not import this module into the GPU inference path.
The reference is already on disk, not an observation from a live vehicle.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from scripts.miniworld_online_ground_truth import (
    ReferenceError, score_trajectories, trajectory_reference, _camera_from_ecef,
)
from .inputs import DATASET, HEAD_RUN, data_dir, ROOT, RUN, sha

AUDIT = ROOT / "runs/v2-pan-training-plan-20261209/audit.json"
RAW_CACHE = Path.home() / ".cache/huggingface/hub/datasets--commaai--comma2k19/snapshots"
CAN_FILES = ("processed_log/CAN/speed/t", "processed_log/CAN/speed/value")
ALIASES = {"day": "tr2", "night": "ts1"}


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _source_record(source):
    key = ALIASES.get(source, source.removeprefix("ds-"))
    _require(source in ALIASES or source.startswith("ds-"), "该输入没有配套的原始定位记录。")
    rows = [r for r in _read(data_dir(key) / "index.json") if r["key"] == key]
    _require(len(rows) == 1, "无法唯一匹配录像片段。")
    row = rows[0]
    folder = Path(row["folder"])
    _require(len(folder.parts) == 3 and folder.parts[0].startswith("Chunk_")
             and folder.parts[1] == row["route"] and folder.parts[2].isdecimal()
             and row["route"].split("|")[-1][:10] == row["day"], "行程、日期与片段不匹配。")
    clip = data_dir(key) / (key + ".npz")
    _require(sha(clip) == row["sha256"], "历史输入文件与片段清单不符。")
    with np.load(clip, allow_pickle=False) as z:
        ids, times, speeds, can = [z[name] for name in (
            "history_ids", "history_time_s", "history_speed_mps", "history_speed_time_s")]
    if source in ALIASES:
        meta = _read(RUN / "inputs" / (source + ".json"))
        obs = RUN / "inputs" / (source + ".npz")
        _require(all(row[k] == meta[k] for k in ("key", "route", "folder", "anchor", "sha256",
                                                 "history_sha256", "video_sha256"))
                 and sha(obs) == meta["input_sha256"], "演示别名与录像来源不符。")
        with np.load(obs, allow_pickle=False) as z:
            _require(hashlib.sha256(z["rgb"].tobytes()).hexdigest() == row["history_sha256"]
                     and all(np.array_equal(z[k], v) for k, v in
                             (("ids", ids), ("times", times), ("speeds", speeds))),
                     "演示输入与原片段不一致。")
    return row, ids, times, speeds, can


def _score(source, driver):
    row, ids, times, speeds, can = _source_record(source)
    anchor = row["anchor"]
    # The 8782 wrapper adds these identifiers to bare SharedDriver predictions.
    for key, expected in (("key", row["key"]), ("source_sha256", row["sha256"]),
                          ("cutoff_frame", anchor), ("history_ids", ids.tolist()),
                          ("frame", "current camera/device origin; x forward, y left; meters (not vehicle center)")):
        _require(key not in driver or driver[key] == expected, "预测与待评分片段的身份或坐标系不符。")
    expected_ids = (anchor + np.arange(-30, 1, 10)[:, None] + np.arange(-6, 1, 2)).ravel()
    _require(np.array_equal(ids, expected_ids) and ids.dtype.kind in "iu" and ids[0] >= 0,
             "历史原帧号不满足四组观测的要求。")
    for key, recorded in (("history_timestamp_s", times), ("history_speed_mps", speeds),
                          ("speed_timestamp_s", can)):
        _require(recorded.shape == (16,) and np.array_equal(driver[key], recorded[3::4]),
                 "驾驶输入的四个观测时刻或车速与该录像不符。")
    _require(np.isfinite(speeds).all() and np.all(speeds >= 0)
             and np.all((times >= can) & (times - can <= 0.1)), "历史车速超时或晚于对应画面。")

    snapshot = _read(DATASET / "check.json")["snapshot"]
    _require(len(snapshot) == 40 and all(c in "0123456789abcdef" for c in snapshot),
             "原始数据版本标识无效。")
    folder = RAW_CACHE / snapshot / "raw_data" / row["folder"]
    hashes = _read(HEAD_RUN / "curve_audit.json" if row["key"].startswith("curve-") else AUDIT)["sources_sha256"]
    _require(sha(folder / "video.hevc") == row["video_sha256"], "原视频哈希与片段清单不符。")
    # Each recording is fully available on disk. This is post-hoc scoring,
    # not a claim that four seconds elapsed in a real-time replay.
    ref = trajectory_reference(folder, anchor, anchor + 80)
    raw_sha = {**ref["raw_sha256"], **{k: sha(folder / k) for k in CAN_FILES}}
    for key, digest in raw_sha.items():
        _require(digest == hashes[f"raw_data/{row['folder']}/{key}"], "定位或车速记录与采集清单不符。")
    native, can_t, can_v = [np.load(folder / k, allow_pickle=False).ravel()
                            for k in ("global_pose/frame_times", *CAN_FILES)]
    gaps = np.diff(native[ids[0]:anchor + 1])
    _require(np.array_equal(native[ids], times) and np.all((gaps >= .025) & (gaps <= .075)),
             "历史时间戳与原始帧号不匹配，或中间存在跳帧。")
    _require(can_t.shape == can_v.shape and np.all(np.diff(can_t) >= 0), "原始车速记录时间顺序异常。")
    indices = np.searchsorted(can_t, times, side="right") - 1
    _require(indices.min() >= 0 and np.array_equal(can_t[indices], can)
             and np.array_equal(can_v[indices], speeds), "未找到与预测输入匹配的原始车速。")
    scores = score_trajectories({**driver, "status": "ready"}, ref, speeds[-1])
    # A separate, native +0.8 s measurement for the short camera shot.
    # The 4 s reference above has knots at 0.5 s intervals, not at +0.8 s.
    end = anchor + 16
    offset = float(native[end]-native[anchor]-.8)
    endpoint = None
    quat = np.load(folder/'global_pose/frame_orientations', allow_pickle=False)
    rotation = _camera_from_ecef(quat[anchor])
    directions = np.stack([rotation @ _camera_from_ecef(quat[j]).T[:,0]
                           for j in ref['future_frame_indices']])
    recorded_yaw = np.degrees(np.arctan2(directions[:,1], directions[:,0]))
    _require(recorded_yaw.shape==(8,) and np.isfinite(recorded_yaw).all(), "记录朝向无效。")
    if abs(offset) <= .025:
        pos = np.load(folder/'global_pose/frame_positions', allow_pickle=False)
        delta = rotation @ (pos[end]-pos[anchor])
        forward = (rotation @ _camera_from_ecef(quat[end]).T)[:,0]
        endpoint = dict(frame=end, time_error_ms=offset*1000,
                        xy_m=[float(delta[0]),float(-delta[1])],
                        yaw_right_deg=float(np.degrees(np.arctan2(forward[1],forward[0]))))
    return dict(
        available=True, reason="", source=source, route=row["route"], folder=row["folder"],
        date=row["day"], snapshot=snapshot, cutoff_frame=anchor, cutoff_timestamp_s=ref["timestamp_s"],
        reference_kind="comma2k19 融合定位估计，离线事后核验", coordinate=ref["coordinate"],
        raw_sha256={**raw_sha, "video.hevc": row["video_sha256"]}, clip_sha256=row["sha256"],
        future_frame_indices=ref["future_frame_indices"], future_timestamp_s=ref["future_timestamp_s"],
        alignment_error_s=ref["alignment_error_s"],
        max_alignment_error_ms=float(np.max(np.abs(ref["alignment_error_s"])) * 1000),
        trajectory=ref["target_xy_m"], baseline_trajectory=scores["CAN_CV_target_xy_m"],
        recorded_08=endpoint, recorded_yaw_right_deg=recorded_yaw.tolist(),
        selected=scores["selected"], ade_m=scores["top1_ADE_m"], fde_m=scores["top1_FDE_m"],
        errors_m=scores["top1_per_horizon_error_m"],
        baseline_ade_m=scores["CAN_CV_ADE_m"], baseline_fde_m=scores["CAN_CV_FDE_m"],
    )


def driver_reference(source, driver):
    """Score on the host after prediction. Missing data never substitute a synthetic track."""
    try:
        _require(isinstance(source, str) and isinstance(driver, dict)
                 and driver.get("available", True) is True
                 and driver.get("status", "ready") == "ready", "没有可核验的驾驶预测。")
        return _score(source, driver)
    except FileNotFoundError:
        reason = "缺少原视频、融合定位、车速或匹配清单。"
    except ReferenceError as exc:
        reason = "定位时间、坐标或驾驶候选校验失败。" + str(exc)
    except (ValueError, TypeError, KeyError, OSError, IndexError, BadZipFile, EOFError) as exc:
        reason = "数据配对失败。" + str(exc)
    return dict(available=False, reason=reason, trajectory=None, baseline_trajectory=None,
                ade_m=None, fde_m=None, baseline_ade_m=None, baseline_fde_m=None)
