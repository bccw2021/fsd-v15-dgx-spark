"""Predeclared CPU geometry calibration on the old 16-window dev set only."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shlex
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from evaluate_miniworld_expanded import score_prediction
from measure_miniworld_perceptual import load_metric, metric_sanity
from miniworld_geometry_prior import predict_geometry_prior
from miniworld_runtime import ROOT, sha256, write_json
from run_miniworld_motion import inventory, load_samples


GAINS = (0., .1, .25, .5, 1.)
SOURCE_FILES = ("scripts/evaluate_miniworld_geometry.py", "scripts/miniworld_geometry_prior.py",
                "scripts/evaluate_miniworld_expanded.py", "scripts/measure_miniworld_perceptual.py",
                "scripts/run_miniworld_motion.py", "scripts/miniworld_runtime.py")


def mode_name(gain):
    return "geometry_" + f"{gain:g}".replace(".", "p")


def make_contact(path, arrays):
    columns = (0, 1, 2, 4, 6, 8)
    modes = ("truth",) + tuple(mode_name(gain) for gain in GAINS)
    tile_w, tile_h, label_w, row_h = 224, 128, 116, 149
    canvas = Image.new("RGB", (label_w + tile_w * len(columns), row_h * len(modes)), "white")
    draw = ImageDraw.Draw(canvas)
    for row, mode in enumerate(modes):
        draw.text((5, row * row_h + 23), mode, fill="black")
        for col, frame in enumerate(columns):
            x, y = label_w + col * tile_w, row * row_h
            draw.text((x+4, y+3), f"t={frame/10:.1f}s", fill="black")
            image = Image.fromarray(arrays[mode][frame]).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            canvas.paste(image, (x, y+20))
    canvas.save(path)


def aggregate(rows):
    summaries = []
    for gain in GAINS:
        selected = [row for row in rows if row["translation_gain"] == gain]
        route_rows = defaultdict(list)
        for row in selected:
            route_rows[row["route"]].append(row)
        per_route = {}
        for route, values in sorted(route_rows.items()):
            per_route[route] = {key: float(np.mean([value[key] for value in values]))
                                for key in ("psnr_db", "ssim", "lpips", "future_valid_fraction", "renderer_seconds")}
            per_route[route]["windows"] = len(values)
        means = {key: float(np.mean([value[key] for value in per_route.values()]))
                 for key in ("psnr_db", "ssim", "lpips", "future_valid_fraction", "renderer_seconds")}
        summaries.append({"translation_gain": gain, "mode": mode_name(gain),
                          "windows": len(selected), "routes": len(per_route),
                          "equal_route_mean": means, "per_route": per_route})
    return summaries


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--source-run", type=Path, default=ROOT / "runs/miniworld-motion-20261207")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/miniworld-optimize-20261207/geometry-diagnostic")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("This diagnostic requires explicit CUDA_VISIBLE_DEVICES='' and CPU-only execution")
    if torch.cuda.is_available():
        raise RuntimeError("GPU visibility is not allowed for this diagnostic")
    inv = inventory(args.source_run)
    dev_rows = {sid: row for sid, row in inv["data_rows"].items() if row["eval_partition"] == "dev"}
    routes = sorted({row["route"] for row in dev_rows.values()})
    if len(dev_rows) != 16 or len(routes) != 4:
        raise ValueError("This predeclared diagnostic uses exactly the previous 16 dev windows / four routes")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "plan.json").exists():
        raise FileExistsError("Diagnostic plan already exists; preserve this run and use a distinct output path")
    source_hashes = {name: sha256(ROOT / name) for name in SOURCE_FILES}
    command = shlex.join(sys.argv)
    plan = {"status": "predeclared", "created_utc": datetime.now(timezone.utc).isoformat(),
            "input_partition": "old motion dev only; not an independent test", "windows": 16, "routes": 4,
            "sample_ids": sorted(dev_rows), "route_names": routes,
            "source_manifest_sha256": inv["manifest_sha256"], "source_cache_index_sha256": inv["cache_index_sha256"],
            "source_run": str(args.source_run), "source_sha256": source_hashes,
            "command": command, "runtime_command": "docker exec -e CUDA_VISIBLE_DEVICES= -w /work fsd-miniworld-single-20261207 .venvs/depth/bin/python " + command,
            "translation_gains": list(GAINS), "depth_scale": 1., "future_frames": 8, "fps": 10.,
            "fill": "current", "visibility_atol_m": 1e-4, "visibility_rtol": 1e-3,
            "selection": "Minimum equal-route mean LPIPS on these 16 old dev windows; lower gain breaks exact ties. Zero is eligible. No claims of independent generalization.",
            "metrics": "Existing LPIPS-SqueezeNet 0.1.4, RGB SSIM Gaussian11 sigma1.5, PSNR. Frames 1..8 only; exact existing score_prediction implementation.",
            "timing": "CPU renderer only, including assembling nine output frames/masks/metadata; excludes loading, metrics and artifact encoding. First timed sample has no separate warmup.",
            "preview_policy": "Lexicographically first sample ID from every route, chosen before computing metrics. Save every gain, truth, raw splats and validity masks.",
            "future_data_policy": "Only observed rgb[0], depth_m, intrinsic and cutoff-safe CAN enter renderer; future RGB is passed only to scoring."}
    write_json(args.output / "plan.json", plan)
    environment = {"python": platform.python_version(), "platform": platform.platform(),
                   "machine": platform.machine(), "processor": platform.processor(),
                   "packages": {name: version(name) for name in ("torch", "torchvision", "numpy", "Pillow", "scipy")},
                   "torch_cuda_build": torch.version.cuda, "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
                   "cuda_available": torch.cuda.is_available(), "device": "cpu", "torch_threads": torch.get_num_threads(),
                   "torch_interop_threads": torch.get_num_interop_threads(), "executable": sys.executable,
                   "process_cpu_affinity": sorted(os.sched_getaffinity(0)), "command": command}
    write_json(args.output / "environment.json", environment)
    samples = load_samples(args.source_run, inv, {"dev"})
    if {sample["sample_id"] for sample in samples} != set(dev_rows):
        raise ValueError("Loaded dev membership mismatch")
    metric, identity = load_metric(ROOT / ".deps/miniworld")
    sanity = metric_sanity(metric)
    write_json(args.output / "metric-identity.json", {"metric": identity, "sanity": sanity})
    preview_ids = {min(sample["sample_id"] for sample in samples if sample["route"] == route) for route in routes}
    rows, artifacts = [], []
    start = time.perf_counter()
    with (args.output / "rows.jsonl").open("x") as stream:
        for sample_index, sample in enumerate(samples):
            truth = sample["rgb"].numpy()
            arrays = {"truth": truth} if sample["sample_id"] in preview_ids else None
            for gain in GAINS:
                t0 = time.perf_counter()
                output = predict_geometry_prior(sample, translation_gain=gain, depth_scale=1., future_frames=8, fps=10., fill="current")
                elapsed = time.perf_counter() - t0
                score = score_prediction(metric, output["frames"], truth)
                row = {"sample_id": sample["sample_id"], "route": sample["route"],
                       "recording_day": sample["recording_day"], "partition": "dev",
                       "translation_gain": gain, "mode": mode_name(gain), "depth_scale": 1.,
                       **score, "future_valid_fraction": float(output["valid"][1:].mean()),
                       "renderer_seconds": elapsed, "renderer_metadata": output["metadata"]}
                rows.append(row)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                if arrays is not None:
                    mode = mode_name(gain)
                    arrays[mode] = output["frames"]
                    arrays[mode+"_raw"] = output["warped_rgb"]
                    arrays[mode+"_valid"] = output["valid"]
            if arrays is not None:
                stem = sample["sample_id"]
                np.savez_compressed(args.output / f"{stem}-frames.npz", **arrays)
                make_contact(args.output / f"{stem}-contact.png", arrays)
                for suffix in ("-frames.npz", "-contact.png"):
                    path = args.output / (stem+suffix)
                    artifacts.append({"sample_id": stem, "route": sample["route"], "file": path.name, "sha256": sha256(path)})
            progress = {"status": "running", "completed_windows": sample_index+1, "total_windows": len(samples),
                        "completed_rows": len(rows), "elapsed_seconds": time.perf_counter()-start,
                        "latest_sample_id": sample["sample_id"]}
            write_json(args.output / "progress.json", progress)
            print(json.dumps(progress), flush=True)
    if source_hashes != {name: sha256(ROOT / name) for name in SOURCE_FILES}:
        raise RuntimeError("Source changed during calibration")
    summaries = aggregate(rows)
    selected = min(summaries, key=lambda row: (row["equal_route_mean"]["lpips"], row["translation_gain"]))
    result = {"status": "complete", "completed_utc": datetime.now(timezone.utc).isoformat(),
              "plan_sha256": sha256(args.output / "plan.json"), "source_sha256": source_hashes,
              "environment_sha256": sha256(args.output / "environment.json"),
              "metric_identity_sha256": sha256(args.output / "metric-identity.json"),
              "rows_sha256": sha256(args.output / "rows.jsonl"),
              "windows": len(samples), "routes": len(routes), "rows": rows, "summaries": summaries,
              "selected_translation_gain": selected["translation_gain"],
              "selected_dev_equal_route_mean": selected["equal_route_mean"],
              "artifacts": artifacts, "elapsed_seconds": time.perf_counter()-start,
              "interpretation": "Old dev calibration only. No new dev or test read. Geometry prior is a diagnostic candidate, not a trained MiniWorld replacement."}
    write_json(args.output / "metrics.json", result)
    write_json(args.output / "progress.json", {"status": "complete", "completed_windows": len(samples),
                                               "completed_rows": len(rows), "elapsed_seconds": result["elapsed_seconds"]})
    print(json.dumps({"status": "complete", "summaries": summaries, "selected_translation_gain": selected["translation_gain"]}), flush=True)


if __name__ == "__main__":
    main()
