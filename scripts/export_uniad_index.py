"""Extract camera calibration and ego motion from the pinned public UniAD metadata.
The DGX pack already contains the resulting JSONL. No pickle is needed to use it.
"""
import argparse
import gzip
import hashlib
import json
import math
import pickle
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIRST = "ca9a282c9e77460f8360f564131a8af5"
SHA256 = {
    "train": "e0d727dbc6abe11781449ba840a193ada0d8ce178478c01b2f37815950b9ba57",
    "val": "725eaabd9711a8a532f912393d5fa8fc57d0f9d0669da319c867d759eaf75550",
}
CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
           "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")


def latin1(value, encoding):
    if encoding != "latin1":
        raise ValueError(f"Unexpected pickle encoding: {encoding}")
    return value.encode("latin1")


class SourceReader(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            from numpy._core import multiarray
        except ImportError:
            from numpy.core import multiarray
        allowed = {
            ("numpy.core.multiarray", "_reconstruct"): multiarray._reconstruct,
            ("numpy.core.multiarray", "scalar"): multiarray.scalar,
            ("numpy", "ndarray"): np.ndarray, ("numpy", "dtype"): np.dtype,
            ("__builtin__", "bytes"): bytes, ("_codecs", "encode"): latin1,
        }
        if (module, name) not in allowed:
            raise ValueError(f"Unexpected pickle global: {module}.{name}")
        return allowed[module, name]


def load_source(path, split):
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != SHA256[split]:
            raise ValueError(f"{split}: input SHA256 does not match the pinned source")
        f.seek(0)
        db = SourceReader(f).load()
    if db["metadata"]["version"] != "v1.0-trainval":
        raise ValueError("Incorrect nuScenes data version")
    return db["infos"]


def transform(rotation, translation):
    q = np.array(rotation, dtype=np.float64)
    w, x, y, z = q / np.linalg.norm(q)
    result = np.eye(4)
    result[:3, :3] = [
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ]
    result[:3, 3] = translation
    return result


def make_frame(raw, split, previous):
    pose = transform(raw["ego2global_rotation"], raw["ego2global_translation"])
    stamp = int(raw["timestamp"])
    velocity = np.zeros(2)
    if previous:
        dt = (stamp - previous["timestamp_us"]) / 1e6
        if dt <= 0:
            raise ValueError("Non-increasing reference time")
        velocity = (pose[:2, 3] - np.array(previous["global_from_vehicle"])[:2, 3]) / dt
    yaw = math.atan2(pose[1, 0], pose[0, 0])
    forward_speed = velocity @ [math.cos(yaw), math.sin(yaw)]
    cameras = {}
    for name in CAMERAS:
        cam = raw["cams"][name]
        global_from_cam_ego = transform(cam["ego2global_rotation"], cam["ego2global_translation"])
        ego_from_cam = transform(cam["sensor2ego_rotation"], cam["sensor2ego_translation"])
        vehicle_from_camera = np.linalg.solve(pose, global_from_cam_ego @ ego_from_cam)
        original = Path(cam["data_path"])
        if original.parent.name != name or name not in original.name:
            raise ValueError(f"Unexpected camera path {original}")
        cameras[name] = {
            "path": f"samples/{name}/{original.name}", "timestamp_us": int(cam["timestamp"]),
            "intrinsic": np.asarray(cam["cam_intrinsic"]).round(10).tolist(),
            "vehicle_from_camera": vehicle_from_camera.round(11).tolist(),
        }
    return {
        "split": split, "scene_token": raw["scene_token"], "token": raw["token"],
        "frame_idx": int(raw["frame_idx"]), "timestamp_us": stamp,
        "global_from_vehicle": pose.round(11).tolist(), "speed_mps": round(float(forward_speed), 8),
        "cameras": cameras,
    }


def make_window(history, future):
    times = np.array([r["timestamp_us"] for r in history + future], dtype=np.int64)
    gaps = np.diff(times)
    if gaps.min() < 350_000 or gaps.max() > 650_000:
        return None
    frame = history[-1]
    pose = np.asarray(frame["global_from_vehicle"])
    yaw = math.atan2(pose[1, 0], pose[0, 0])
    c, s = math.cos(yaw), math.sin(yaw)
    # A global row vector multiplied on the right by R is in vehicle axes.
    rotation = np.array([[c, -s], [s, c]])
    future_dt = (times[4:] - times[3]) / 1e6
    global_xy = np.asarray([f["global_from_vehicle"] for f in future])[:, :2, 3]
    target = (global_xy - pose[:2, 3]) @ rotation
    previous_xy = np.asarray(history[-2]["global_from_vehicle"])[:2, 3]
    velocity = ((pose[:2, 3] - previous_xy) @ rotation) / (gaps[2] / 1e6)
    causal = all(cam["timestamp_us"] <= f["timestamp_us"]
                 for f in history for cam in f["cameras"].values())
    return {
        "split": frame["split"], "scene_token": frame["scene_token"], "token": frame["token"],
        "history": [r["token"] for r in history], "future": [r["token"] for r in future],
        "future_xy_m": target.round(8).tolist(), "future_dt_s": future_dt.tolist(),
        "cv_velocity_xy_mps": velocity.round(8).tolist(), "speed_mps": frame["speed_mps"],
        "causal_images": causal,
    }


def write_line(stream, record):
    stream.write((json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n").encode())


def export_split(raw_dir, split, frame_out, window_out, out_dir, first_only):
    groups = defaultdict(list)
    infos = load_source(raw_dir / f"nuscenes_infos_temporal_{split}.pkl", split)
    first_scene = next((x["scene_token"] for x in infos if x["token"] == FIRST), None)
    for raw in infos:
        if split == "train" and first_only and raw["scene_token"] != first_scene:
            continue
        groups[raw["scene_token"]].append(raw)
    counts = {"scenes": len(groups), "frames": 0, "windows": 0, "causal_windows": 0}
    for scene in sorted(groups):
        rows = sorted(groups[scene], key=lambda x: x["frame_idx"])
        frames = []
        for i, row in enumerate(rows):
            if (row["frame_idx"] != i or row["prev"] != (rows[i-1]["token"] if i else "")
                    or row["next"] != (rows[i+1]["token"] if i+1 < len(rows) else "")):
                raise ValueError(f"Broken scene chain: {scene} frame {i}")
            frame = make_frame(row, split, frames[-1] if frames else None)
            frames.append(frame)
            write_line(frame_out, frame)
        counts["frames"] += len(frames)
        for i in range(3, len(frames)-8):
            history, future = frames[i-3:i+1], frames[i+1:i+9]
            window = make_window(history, future)
            if window is None:
                continue
            write_line(window_out, window)
            counts["windows"] += 1
            counts["causal_windows"] += int(window["causal_images"])
            if history[0]["token"] == FIRST:
                images = [camera["path"] for f in history for camera in f["cameras"].values()]
                sample = ROOT / "samples" / "surround"
                missing = [path for path in images if not (sample / Path(path).name).is_file()]
                (out_dir / "first_window.json").write_text(json.dumps(
                    {**window, "images": images, "missing_from_bundle": missing},
                    ensure_ascii=False, indent=2) + "\n")
                (out_dir / "first_window_missing_images.txt").write_text("\n".join(missing) + "\n")
    return counts


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, help="Directory with pinned nuscenes_infos_temporal_train/val.pkl")
    cli.add_argument("--out", type=Path, required=True, help="Empty output directory")
    cli.add_argument("--first-train-scene-only", action="store_true")
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        cli.error("Choose an empty output directory")
    with ExitStack() as stack:
        streams = []
        for name in ("frames", "windows"):
            f = stack.enter_context((args.out / (name + ".jsonl.gz")).open("wb"))
            streams.append(stack.enter_context(gzip.GzipFile(filename="", mode="wb",
                                          fileobj=f, compresslevel=5, mtime=0)))
        totals = {}
        for split in ("train", "val"):
            totals[split] = export_split(args.source, split, *streams, args.out, args.first_train_scene_only)
            print(split, totals[split], flush=True)
    (args.out / "index_stats.json").write_text(json.dumps(totals, indent=2) + "\n")


if __name__ == "__main__":
    main()
