"""Export a small, causal comma2k19 front-camera video forecast dataset.

RGB after the cutoff and optimized camera poses are supervision only. No future
pose, future RGB feature, or synthetic replacement is exported as an input.
The shared UVE must encode history_rgb only; rgb[0] is the same observed cutoff.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import io
import json
import math
from pathlib import Path
import platform
import shlex
import sys
import time
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_comma_pilot import camera_from_ecef, digest, latest_past, rank, save_json, select_segments

CAMERA_SOURCE_COMMIT = "4c7f1a6e1957745beadc1def0e7225f559b09a2a"
CAMERA_SOURCE_URL = f"https://github.com/commaai/comma2k19/blob/{CAMERA_SOURCE_COMMIT}/utils/camera.py"
NATIVE_HW = (874, 1164)
NATIVE_INTRINSIC = np.array([[910., 0., 582.], [0., 910., 437.], [0., 0., 1.]])


def crop_geometry(native_hw=NATIVE_HW, output_hw=(256, 448)):
    """Largest integer center crop at the target aspect, then isotropic resize.

    Pixel centers have integer coordinates. The affine includes PIL's half-pixel
    resize mapping, so it is also used to transform the nominal EON intrinsics.
    """
    h, w = map(int, native_hw)
    oh, ow = map(int, output_hw)
    if min(h, w, oh, ow) <= 0:
        raise ValueError("Image dimensions must be positive")
    divisor = math.gcd(oh, ow)
    unit_h, unit_w = oh // divisor, ow // divisor
    multiple = min(h // unit_h, w // unit_w)
    if multiple == 0:
        raise ValueError("Native image too small for requested aspect ratio")
    ch, cw = multiple * unit_h, multiple * unit_w
    left, top = (w - cw) // 2, (h - ch) // 2
    scale = ow / cw
    affine = np.array([[scale, 0., -left * scale + (scale - 1.) / 2.],
                       [0., scale, -top * scale + (scale - 1.) / 2.],
                       [0., 0., 1.]])
    return (left, top, left + cw, top + ch), affine


def choose_windows(times, positions, orientations, can_times, can_values, *,
                   count=2, video_frames=9, stride=2, history_frames=4):
    """Select earliest valid disjoint intervals, including all label support.

    Native cadence is about 20 Hz. Start after two seconds; scan in one-second
    increments. Temporal gap checks include every native frame between history
    and the last trajectory label, even though only selected RGB is decoded.
    """
    times = np.asarray(times, dtype=np.float64).reshape(-1)
    positions, orientations = np.asarray(positions), np.asarray(orientations)
    can_times = np.asarray(can_times, dtype=np.float64).reshape(-1)
    can_values = np.asarray(can_values, dtype=np.float64).reshape(-1)
    if video_frames < 5 or (video_frames - 1) % 4:
        raise ValueError("Wan video length must be 4n+1 and at least five")
    if min(count, stride, history_frames) <= 0:
        raise ValueError("Window parameters must be positive")
    if positions.shape != (len(times), 3) or orientations.shape != (len(times), 4):
        raise ValueError("Frame/pose shape mismatch")
    if any(not np.isfinite(a).all() for a in (times, positions, orientations, can_times, can_values)):
        raise ValueError("Nonfinite metadata")
    if np.any(np.diff(times) <= 0) or np.any((can_values < 0) | (can_values > 70)):
        raise ValueError("Invalid timestamps or speed")
    if len(can_times) == 0 or len(can_times) != len(can_values) or np.any(np.diff(can_times) < 0):
        raise ValueError("Missing or invalid CAN metadata")
    windows, rejected = [], Counter()
    previous_end = -1
    first = max(40, (history_frames - 1) * stride)
    required_ahead = max((video_frames - 1) * stride, 80)
    for cutoff in range(first, len(times) - required_ahead, 20):
        history = cutoff - np.arange(history_frames - 1, -1, -1) * stride
        target = cutoff + np.arange(video_frames) * stride
        trajectory = cutoff + np.arange(1, 9) * 10
        support_end = max(target[-1], trajectory[-1])
        if history[0] <= previous_end:
            rejected["overlapping_interval"] += 1
            continue
        native_dt = np.diff(times[history[0]:support_end + 1])
        if np.any((native_dt < .025) | (native_dt > .075)):
            rejected["native_timestamp_gap"] += 1
            continue
        if (np.any(np.abs(np.diff(times[target]) - .05 * stride) > .025)
                or np.any(np.abs((times[trajectory] - times[cutoff]) - .5 * np.arange(1, 9)) > .05)):
            rejected["sample_timestamp_gap"] += 1
            continue
        speed, valid, speed_time = latest_past(can_times, can_values, times[history], max_age=.1)
        if not valid.all():
            rejected["no_recent_past_CAN"] += 1
            continue
        rotation = camera_from_ecef(orientations[cutoff])
        local = (positions[trajectory] - positions[cutoff]) @ rotation.T
        dt = times[trajectory] - times[cutoff]
        windows.append({"cutoff_frame_index": int(cutoff), "raw_frame_indices": target.tolist(),
                        "history_raw_frame_indices": history.tolist(),
                        "trajectory_label_raw_frame_indices": trajectory.tolist(),
                        "timestamp_s": times[target].tolist(),
                        "history_timestamp_s": times[history].tolist(),
                        "cutoff_timestamp_s": float(times[cutoff]),
                        "history_speed_mps": speed.tolist(),
                        "history_speed_timestamp_s": speed_time.tolist(),
                        "future_xy_m": (local[:, :2] * [1, -1]).tolist(),
                        "future_dt_s": dt.tolist(),
                        "can_cv_xy_m": np.column_stack((speed[-1] * dt, np.zeros(8))).tolist(),
                        "label_support_end_timestamp_s": float(times[support_end])})
        previous_end = support_end
        if len(windows) == count:
            break
    return windows, dict(rejected)


class SegmentSource:
    """Read local extracted members when available, otherwise stream the ZIP."""

    def __init__(self, snapshot, entry):
        self.entry = entry
        self.extracted = Path(snapshot) / "raw_data" / entry["folder"]
        self.archive = zipfile.ZipFile(entry["archive"])
        self.hashes = {}
        self.locations = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.archive.close()

    def open(self, suffix):
        path = self.extracted / suffix
        if path.is_file():
            self.locations[suffix] = {"kind": "extracted_file", "path": str(path)}
            return path.open("rb")
        name = self.entry["folder"] + "/" + suffix
        self.locations[suffix] = {"kind": "zip_member", "archive": self.entry["archive"], "member": name}
        return self.archive.open(name)

    def array(self, suffix):
        with self.open(suffix) as stream:
            raw = stream.read()
        self.hashes[suffix] = hashlib.sha256(raw).hexdigest()
        return np.load(io.BytesIO(raw), allow_pickle=False)

    def hash_video(self):
        h = hashlib.sha256()
        with self.open("video.hevc") as stream:
            for block in iter(lambda: stream.read(8 << 20), b""):
                h.update(block)
        self.hashes["video.hevc"] = h.hexdigest()


def decode_selected(source, indices, output_hw):
    import av
    from PIL import Image

    wanted = set(map(int, indices))
    if not wanted or min(wanted) < 0:
        raise ValueError("No valid frames requested")
    crop, affine = crop_geometry(NATIVE_HW, output_hw)
    frames, decoded = {}, 0
    with source.open("video.hevc") as stream, av.open(stream, format="hevc") as video:
        video.streams.video[0].thread_count = 2
        for index, frame in enumerate(video.decode(video=0)):
            decoded += 1
            if (frame.height, frame.width) != NATIVE_HW:
                raise ValueError(f"EON profile does not match native image {(frame.height, frame.width)}")
            if index in wanted:
                image = frame.to_image().convert("RGB").crop(crop)
                frames[index] = np.asarray(image.resize((output_hw[1], output_hw[0]), Image.Resampling.BILINEAR))
            if index == max(wanted):
                break
    if set(frames) != wanted:
        raise ValueError(f"Video ended early; missing frame indices {sorted(wanted - frames.keys())}")
    return frames, {"decoded_prefix_frames": decoded, "unique_selected_frames": len(frames),
                    "native_hw": list(NATIVE_HW), "crop_ltrb": list(crop),
                    "image_affine": affine.tolist(), "intrinsic": (affine @ NATIVE_INTRINSIC).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-routes", type=int, default=2)
    parser.add_argument("--val-routes", type=int, default=1)
    parser.add_argument("--windows-per-route", type=int, default=2)
    parser.add_argument("--video-frames", type=int, default=9)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new preparation output directory")
    if min(args.train_routes, args.val_routes, args.windows_per_route) < 1:
        raise ValueError("Both splits need positive route and window counts")
    if args.height % 16 or args.width % 16:
        raise ValueError("Image dimensions must be multiples of 16")
    if args.video_frames < 5 or (args.video_frames - 1) % 4:
        raise ValueError("Video length must be 4n+1")
    entries, route_split = select_segments(args.snapshot, args.train_routes, args.val_routes, args.seed)
    args.output.mkdir(parents=True)
    (args.output / "samples").mkdir()
    manifest = {"schema": "miniworld-single-camera-v1", "status": "preparing",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "command": shlex.join([sys.executable, *sys.argv]),
                "snapshot": str(args.snapshot), "snapshot_revision": args.snapshot.name,
                "seed": args.seed, "selected_segments": entries, "route_split": route_split,
                "samples": [], "segments": [], "failures": [],
                "contract": {"camera": "single real comma2k19 front EON camera", "cameras": 1,
                             "history_frames": 4, "video_frames": args.video_frames,
                             "image_hw": [args.height, args.width], "native_nominal_fps": 20,
                             "source_frame_stride": args.stride, "nominal_video_fps": 20 / args.stride,
                             "target_mode": "causal_future_forecast", "observed_video_reconstruction": False,
                             "cutoff": "rgb[0] == history_rgb[-1]; only history_rgb may feed the UVE",
                             "model_inputs": ["history_rgb", "history_timestamp_s", "history_speed_mps",
                                              "history_speed_timestamp_s", "intrinsic"],
                             "supervision_only": ["rgb[1:]", "future_xy_m", "future_dt_s", "can_cv_xy_m"],
                             "future_rgb_as_condition": False, "optimized_pose_as_condition": False,
                             "target_view": "camera-attached front view; constant identity relative view, NOT world ego motion",
                             "future_pose_input": None, "navigation": "unknown",
                             "CAN_max_age_s": .1, "history_gap_rule_s": [.025, .075],
                             "timestamp_note": "per-video-frame boot timestamps; shutter exposure metadata unavailable",
                             "xy_frame": "current camera/device origin, x forward, y left, meters",
                             "not_vehicle_center": True, "trajectory_label_horizon_s": [.5, 1, 1.5, 2, 2.5, 3, 3.5, 4],
                             "split": "recording-day hash and complete routes, inherited seed17 rule",
                             "nonoverlap": "history through last trajectory/video supervision frame within each segment"},
                "camera_profile": {"name": "upstream nominal EON", "per_frame_calibrated": False,
                                   "native_hw": list(NATIVE_HW), "native_intrinsic": NATIVE_INTRINSIC.tolist(),
                                   "source_url": CAMERA_SOURCE_URL, "source_commit": CAMERA_SOURCE_COMMIT,
                                   "preprocess": "integer center crop and isotropic PIL bilinear resize; half-pixel affine"},
                "environment": {"python": platform.python_version(), "device": "cpu",
                                "versions": {name: version(name) for name in ["numpy", "av", "pillow"]}},
                "code_sha256": {"scripts/prepare_miniworld_single.py": digest(__file__),
                                "scripts/prepare_comma_pilot.py": digest(ROOT / "scripts/prepare_comma_pilot.py")}}
    started = time.monotonic()
    for entry in entries:
        try:
            with SegmentSource(args.snapshot, entry) as source:
                times = source.array("global_pose/frame_times").reshape(-1)
                positions = source.array("global_pose/frame_positions")
                orientations = source.array("global_pose/frame_orientations")
                can_t = source.array("processed_log/CAN/speed/t").reshape(-1)
                can_v = source.array("processed_log/CAN/speed/value").reshape(-1)
                windows, rejected = choose_windows(times, positions, orientations, can_t, can_v,
                                                   count=args.windows_per_route, video_frames=args.video_frames,
                                                   stride=args.stride)
                if len(windows) != args.windows_per_route:
                    raise ValueError(f"Only {len(windows)} valid windows; rejection counts {rejected}")
                indices = {i for window in windows for field in ("raw_frame_indices", "history_raw_frame_indices")
                           for i in window[field]}
                rgb, geometry = decode_selected(source, indices, (args.height, args.width))
                source.hash_video()
                segment_key = rank(entry["folder"], args.seed)[:16]
                record = {**entry, "segment_key": segment_key, **geometry,
                          "available_frame_timestamps": len(times), "member_sha256": source.hashes,
                          "member_sources": source.locations, "rejected_candidates": rejected,
                          "valid_windows": len(windows)}
                for ordinal, window in enumerate(windows):
                    sample_id = f"{segment_key}-{ordinal:03d}"
                    relative = Path("samples") / f"{sample_id}.npz"
                    arrays = {key: np.asarray(value, dtype=np.int64 if "indices" in key else np.float64)
                              for key, value in window.items() if isinstance(value, list)}
                    arrays["rgb"] = np.stack([rgb[i] for i in window["raw_frame_indices"]])
                    arrays["history_rgb"] = np.stack([rgb[i] for i in window["history_raw_frame_indices"]])
                    arrays["intrinsic"] = np.asarray(geometry["intrinsic"], dtype=np.float64)
                    arrays["cutoff_timestamp_s"] = np.asarray(window["cutoff_timestamp_s"], dtype=np.float64)
                    if not np.array_equal(arrays["rgb"][0], arrays["history_rgb"][-1]):
                        raise AssertionError("Observed cutoff mismatch")
                    np.savez_compressed(args.output / relative, **arrays)
                    manifest["samples"].append({"sample_id": sample_id, "file": str(relative),
                                                "sha256": digest(args.output / relative),
                                                "split": entry["split"], "route": entry["route"],
                                                "segment_key": segment_key, "source_folder": entry["folder"],
                                                "target_mode": "causal_future_forecast", **window})
                manifest["segments"].append(record)
                print(json.dumps({"prepared_route": entry["route"], "split": entry["split"],
                                  "windows": len(windows), **geometry}), flush=True)
        except Exception as error:
            manifest["failures"].append({**entry, "error": f"{type(error).__name__}: {error}"})
            print(json.dumps({"failed_route": entry["route"], "error": str(error)}), flush=True)
        save_json(args.output / "manifest.json", manifest)
    manifest["status"] = "complete" if not manifest["failures"] else "failed"
    manifest["elapsed_s"] = time.monotonic() - started
    manifest["counts"] = {split: {"windows": sum(s["split"] == split for s in manifest["samples"]),
                                   "routes": len({s["route"] for s in manifest["samples"] if s["split"] == split}),
                                   "segments": sum(s["split"] == split for s in manifest["segments"])}
                          for split in ("train", "val")}
    manifest["counts"]["failed_segments"] = len(manifest["failures"])
    save_json(args.output / "manifest.json", manifest)
    print(json.dumps({"status": manifest["status"], "counts": manifest["counts"],
                      "elapsed_s": manifest["elapsed_s"]}), flush=True)
    if manifest["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
