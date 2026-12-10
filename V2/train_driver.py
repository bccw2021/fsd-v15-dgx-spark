"""Fit a small per-tile/channel affine map to V1 driver teacher features on CPU."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

from shared_driver import (
    ROOT, CALIBRATION, CONTRACT, ENCODER_SHA256, CHECKPOINT_SHA256, digest, pool_feature,
)

BASE = ROOT / "runs/miniworld-optimize-20261207"
INDEX = BASE / "cache/index.json"
MANIFEST = BASE / "data/manifest.json"
TEACHERS = ROOT / "V1/training/driver/external-cache-index.json"


def read(path):
    return json.loads(path.read_text())


def pairs():
    index = read(INDEX)
    if (index["manifest_sha256"] != digest(MANIFEST)
            or index["uve_signature"]["weights_sha256"] != ENCODER_SHA256
            or index["uve_signature"]["contract"] != "depthpro2-s-unbuffered-fp32-native-patch16-v1"):
        raise ValueError("Unexpected source manifest or encoder")
    teachers = {r["source"]["folder"]: r for r in read(TEACHERS)}
    manifest = read(MANIFEST)
    samples = {r["sample_id"]: r for r in manifest["samples"]}
    segments = {r["folder"]: r for r in manifest["segments"]}
    loaded = {}
    group = defaultdict(list)
    for entry in index["samples"]:
        split = entry["partition"]
        if split not in ("train", "dev"):
            continue
        row = samples[entry["sample_id"]]
        segment = segments[row["source_folder"]]
        teacher = teachers[row["source_folder"]]
        frame = row["cutoff_frame_index"]
        if (split != row["eval_partition"] or entry["source_sha256"] != row["sha256"]
                or teacher["route"] != row["route"] or row["route"] != entry["route"]
                or frame % 10 or row["history_raw_frame_indices"][-1] != frame
                or any(teacher["source"]["member_sha256"][k] != segment["member_sha256"][k]
                       for k in ("video.hevc", "global_pose/frame_times"))):
            raise ValueError(f"Inconsistent frame/teacher identity for {entry['sample_id']}")
        path = ROOT / teacher["features"]["path"]
        if path not in loaded:
            if digest(path) != teacher["features"]["sha256"]:
                raise ValueError(f"Teacher file changed: {path}")
            loaded[path] = np.load(path, mmap_mode="r", allow_pickle=False)
        label = loaded[path][frame // 10].reshape(384, 8).T.copy()
        source = INDEX.parent / entry["file"]
        if digest(source) != entry["sha256"]:
            raise ValueError(f"UVE cache changed: {source}")
        obs = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
        if (obs["sample_id"] != entry["sample_id"] or obs["source_sha256"] != row["sha256"]
                or obs["cache_identity_sha256"] != index["identity_sha256"]
                or obs["history_timestamp_s"].tolist() != row["history_timestamp_s"]
                or obs["history_timestamp_s"][-1].item() != row["cutoff_timestamp_s"]):
            raise ValueError(f"Incorrect cutoff: {source}")
        # Only the feature at the observed cutoff and its matched teacher enter the fit.
        feature = pool_feature(obs["uve_features"][-1:])[0]
        group[split].append((feature.contiguous(), torch.from_numpy(label),
                             {"id": row["sample_id"], "route": row["route"],
                              "day": row["recording_day"], "frame": frame,
                              "source_folder": row["source_folder"], "driver_split": teacher["split"]}))
    return group


def pack(rows):
    return (torch.stack([r[0] for r in rows]).double(),
            torch.stack([r[1] for r in rows]).double())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CALIBRATION.parent)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    for name in ("calibration.pt", "report.json", "pairs.json"):
        if (out / name).exists():
            raise FileExistsError(out / name)
    torch.set_num_threads(2)
    group = pairs()
    rows = {split: [r[2] for r in group[split]] for split in ("train", "dev")}
    for key in ("day", "route", "id"):
        if {r[key] for r in rows["train"]} & {r[key] for r in rows["dev"]}:
            raise ValueError(f"Train/dev overlap: {key}")
    x, y = pack(group["train"])
    # Per-tile and per-channel least squares with shrinkage towards unit slope.
    # Eight prior observations of the average channel variance per tile.
    mx, my = x.mean(0), y.mean(0)
    dx, dy = x - mx, y - my
    var = dx.square().sum(0)
    penalty = 8 * (var.mean(1, keepdim=True) / len(x)).clamp_min(1e-8)
    scale = ((dx * dy).sum(0) + penalty) / (var + penalty)
    bias = my - scale * mx
    scale, bias = scale.float(), bias.float()
    report = {}
    for split in ("train", "dev"):
        ids = rows[split]
        x, y = pack(group[split])
        err_raw = (x - y).square().mean(dim=(1, 2))
        err_fit = (x * scale + bias - y).square().mean(dim=(1, 2))
        report[split] = {
            "windows": len(x), "routes": len({r["route"] for r in ids}),
            "dates": len({r["day"] for r in ids}),
            "original_driver_partitions": sorted({r["driver_split"] for r in ids}),
            "feature_rmse_pool": err_raw.mean().sqrt().item(),
            "feature_rmse_calibrated": err_fit.mean().sqrt().item(),
            "per_route_feature_rmse": {
                route: {"pool": err_raw[indices].mean().sqrt().item(),
                        "calibrated": err_fit[indices].mean().sqrt().item(), "windows": len(indices)}
                for route, indices in group_routes(ids).items()}
        }
    if not torch.isfinite(scale).all() or not torch.isfinite(bias).all():
        raise ValueError("Nonfinite solution")
    torch.save({"contract": CONTRACT, "encoder_sha256": ENCODER_SHA256,
                "driver_sha256": CHECKPOINT_SHA256, "scale": scale, "bias": bias}, out / "calibration.pt")
    (out / "pairs.json").write_text(json.dumps(rows, indent=2) + "\n")
    report.update({"sources_sha256": {str(f.relative_to(ROOT)): digest(f)
                    for f in (INDEX, MANIFEST, TEACHERS, Path(__file__).resolve(),
                              Path(__file__).with_name("shared_driver.py").resolve())},
                   "output_sha256": digest(out / "calibration.pt"), "fit": "closed_form_affine",
                   "parameters": scale.numel() + bias.numel(), "prior_examples": 8,
                   "metric": "sqrt(mean over anchors x 8 tiles x 384 channels), encoder feature units",
                   "device": "cpu", "torch": str(torch.__version__), "command": sys.argv,
                   "limits": "Feature target from frozen V1 encoder; evaluation of trajectory accuracy requires real 0.5 s histories. No test partition loaded."})
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    for split in ("train", "dev"):
        print(split, {k: v for k, v in report[split].items() if k != "per_route_feature_rmse"})


def group_routes(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["route"]].append(i)
    return groups


if __name__ == "__main__":
    main()
