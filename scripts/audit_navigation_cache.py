"""Inspect local navigation/driving caches without downloading or unpacking datasets."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import platform
from pathlib import Path
import re
import shlex
import sys
import tarfile
import zipfile


def snapshot(cache, name):
    root = cache / name
    revision = (root / "refs/main").read_text().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"Unexpected cache revision in {root}")
    path = root / "snapshots" / revision
    if not path.is_dir():
        raise FileNotFoundError(path)
    return path


def intern_inventory(path):
    archives = sorted((path / "vln_ce/traj_data/r2r").glob("*.tar.gz"))
    scenes = {p.name.removesuffix(".tar.gz") for p in archives}
    report = {"snapshot": str(path), "revision": path.name,
              "scene_archives_present": len(archives),
              "archive_bytes": sum(p.stat().st_size for p in archives),
              "incomplete_blobs": len(list((path.parents[1] / "blobs").glob("*.incomplete"))),
              "splits": {}, "compatible_with_current_six_camera_driving_index": False}
    for split in ("train", "val_seen", "val_unseen"):
        with gzip.open(path / f"vln_ce/raw_data/r2r/{split}/{split}.json.gz", "rt") as stream:
            episodes = json.load(stream)["episodes"]
        split_scenes = {Path(e["scene_id"]).stem for e in episodes}
        report["splits"][split] = {"raw_episodes": len(episodes), "raw_scenes": len(split_scenes),
                                    "cached_scene_archives": len(scenes & split_scenes)}
    if not archives:
        return report
    archive = min(archives, key=lambda p: (p.stat().st_size, p.name))
    sample = {"archive": str(archive), "metadata": {}, "image_directories": Counter()}
    parquet = None
    with tarfile.open(archive, "r|gz") as stream:
        for member in stream:
            if not member.isfile():
                continue
            name = Path(member.name)
            if name.name in ("info.json", "episodes.jsonl", "tasks.jsonl"):
                if member.size > 4_000_000:
                    raise ValueError(f"Unexpectedly large metadata: {member.name}")
                raw = stream.extractfile(member).read().decode()
                sample["metadata"][name.name] = (json.loads(raw) if name.suffix == ".json"
                                                else [json.loads(line) for line in raw.splitlines() if line])
            elif name.suffix in (".jpg", ".png"):
                sample["image_directories"][name.parent.name] += 1
            elif name.name == "episode_000000.parquet":
                if member.size > 16_000_000:
                    raise ValueError("Unexpectedly large sample parquet")
                parquet = stream.extractfile(member).read()
    if parquet:
        try:
            import numpy as np
            import pyarrow.parquet as pq
        except ImportError:
            sample["native_rows"] = "Requires numpy and pyarrow; archive metadata still inspected"
        else:
            table = pq.read_table(io.BytesIO(parquet))
            rows = table.to_pylist()
            timestamps = np.array([r["timestamp"] for r in rows])
            pose_key = next(k for k in table.column_names if k.startswith("pose."))
            poses = np.array([r[pose_key] for r in rows])
            sample["native_rows"] = {"count": len(rows), "columns": table.column_names,
                                     "action_values": sorted(set(r["action"] for r in rows)),
                                     "duration_in_timestamp_column": float(timestamps[-1] - timestamps[0]),
                                     "median_timestamp_step": float(np.median(np.diff(timestamps))),
                                     "median_pose_translation_step": float(np.median(np.linalg.norm(
                                         np.diff(poses[:, :3, 3], axis=0), axis=1))),
                                     "physical_time_semantics": "unverified; do not infer driving speed"}
    sample["image_directories"] = dict(sample["image_directories"])
    report["sample"] = sample
    report["validation_scope"] = "Enumerated cached paths and fully streamed one scene archive; other archives not integrity-checked"
    return report


def comma_inventory(path):
    counts, routes, archives, missing = Counter(), set(), [], []
    required = ("global_pose/frame_times", "global_pose/frame_positions", "global_pose/frame_orientations",
                "processed_log/CAN/speed/t", "processed_log/CAN/speed/value")
    for archive in sorted((path / "raw_data").glob("*.zip")):
        with zipfile.ZipFile(archive) as stream:
            names = set(stream.namelist())
            videos = sorted(n for n in names if n.endswith("/video.hevc"))
            for video in videos:
                folder = Path(video).parent
                key = "/".join(folder.parts[1:])
                counts[key] += 1
                routes.add(folder.parts[1])
                absent = [suffix for suffix in required if str(folder / suffix) not in names]
                if absent:
                    missing.append({"archive": archive.name, "segment": key, "missing": absent})
            archives.append({"name": archive.name, "bytes": archive.stat().st_size, "videos": len(videos)})
    return {"snapshot": str(path), "revision": path.name, "archives": archives,
            "archive_bytes": sum(a["bytes"] for a in archives), "video_entries": sum(counts.values()),
            "unique_route_segments": len(counts), "routes": len(routes),
            "duplicates": {k: v for k, v in counts.items() if v > 1}, "missing_required_paths": missing,
            "compatible_with_current_six_camera_driving_index": False,
            "validation_scope": "ZIP directory inventory; not complete decode or CRC verification",
            "adaptation": "Separate front-camera experiment; verify calibration and frame alignment, split whole routes, keep retrospective poses out of causal inputs"}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=Path.home() / ".cache/huggingface/hub")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("output already exists; choose a new experiment file")
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": shlex.join([sys.executable, *sys.argv]),
        "environment": {"python": sys.version, "platform": platform.platform()},
        "intern": intern_inventory(snapshot(args.cache, "datasets--InternRobotics--InternData-N1")),
        "comma": comma_inventory(snapshot(args.cache, "datasets--commaai--comma2k19")),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(args.output),
                      "intern_scene_archives": report["intern"]["scene_archives_present"],
                      "intern_unseen_validation_scenes": report["intern"]["splits"]["val_unseen"]["cached_scene_archives"],
                      "comma_unique_segments": report["comma"]["unique_route_segments"],
                      "comma_routes": report["comma"]["routes"]}, indent=2))


if __name__ == "__main__":
    main()
