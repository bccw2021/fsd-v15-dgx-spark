"""Independent CPU LPIPS-SqueezeNet and SSIM on lossless saved video frames.

No generation or training code is imported. Files are <sample_id>-frames.npz
with truth/repeat_current/base/uve uint8 RGB [T,H,W,3]. Frame zero is observed
conditioning and is always excluded. Float arrays require an explicit range.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import shlex
import sys
import time

import numpy as np
from scipy.ndimage import gaussian_filter
import torch


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("repeat_current", "base", "uve")
TRUNK_FILE = "squeezenet1_1-b8a52dc0.pth"
TRUNK_URL = "https://download.pytorch.org/models/" + TRUNK_FILE


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def rgb01(array, float_range=None):
    if array.ndim != 4 or array.shape[-1] != 3 or array.shape[0] < 2:
        raise ValueError("Expected RGB video [T,H,W,3], with an observed frame and future frames")
    if min(array.shape[1:3]) < 32:
        raise ValueError("Image dimensions must be at least 32 for LPIPS-SqueezeNet")
    if array.dtype == np.uint8:
        return array.astype(np.float32) / 255.0
    if not np.issubdtype(array.dtype, np.floating) or float_range is None:
        raise ValueError("Use uint8 RGB, or explicitly specify --float-range for float arrays")
    if not np.isfinite(array).all():
        raise ValueError("Nonfinite saved RGB")
    low = -1 if float_range == "neg1_1" else 0
    if array.min() < low - 1e-6 or array.max() > 1 + 1e-6:
        raise ValueError(f"Saved RGB exceeds declared range {float_range}")
    value = array.astype(np.float32)
    return np.clip((value + 1) / 2 if low == -1 else value, 0, 1)


def ssim_rgb(predicted, truth):
    """SSIM: 11x11 Gaussian sigma1.5, population covariance, RGB mean.

    Evaluate only centers with a complete 11x11 window. Inputs are [H,W,3]
    in [0,1]; constants K1=.01, K2=.03 and range=1. No color conversion.
    """
    a, b = predicted.astype(np.float64), truth.astype(np.float64)
    if a.shape != b.shape or a.ndim != 3 or a.shape[-1] != 3:
        raise ValueError("SSIM expects matching HWC RGB images")
    def blur(x):
        return gaussian_filter(x, sigma=(1.5, 1.5, 0), mode="reflect", truncate=3.5)
    ma, mb = blur(a), blur(b)
    va, vb = np.maximum(blur(a * a) - ma * ma, 0), np.maximum(blur(b * b) - mb * mb, 0)
    covariance = blur(a * b) - ma * mb
    score = ((2 * ma * mb + .01 ** 2) * (2 * covariance + .03 ** 2) /
             ((ma * ma + mb * mb + .01 ** 2) * (va + vb + .03 ** 2)))
    return float(score[5:-5, 5:-5].mean())


def load_metric(deps):
    if str(deps) not in sys.path:
        sys.path.insert(0, str(deps))
    import lpips
    if version("lpips") != "0.1.4":
        raise RuntimeError("This metric contract pins lpips==0.1.4")
    cache = deps / "torch-cache"
    trunk = cache / "checkpoints" / TRUNK_FILE
    linear = Path(lpips.__file__).parent / "weights/v0.1/squeeze.pth"
    if not trunk.is_file() or not linear.is_file():
        raise FileNotFoundError(f"Prepare official SqueezeNet and LPIPS weights locally before evaluation: {trunk}")
    trunk_hash = digest(trunk)
    if not trunk_hash.startswith("b8a52dc0"):
        raise ValueError("SqueezeNet checkpoint fails torchvision's published filename hash prefix")
    torch.hub.set_dir(str(cache))
    metric = lpips.LPIPS(net="squeeze", version="0.1", pretrained=True,
                         pnet_rand=False, pnet_tune=False, model_path=str(linear),
                         eval_mode=True, verbose=False).cpu().eval().requires_grad_(False)
    identity = {"name": "LPIPS-SqueezeNet", "package": "lpips", "package_version": version("lpips"),
                "metric_version": "0.1", "trunk": "SqueezeNet1_1 ImageNet1K_V1", "device": "cpu",
                "trunk_weights": {"path": str(trunk), "sha256": trunk_hash, "source_url": TRUNK_URL},
                "linear_weights": {"path": str(linear), "sha256": digest(linear),
                                   "source": "lpips==0.1.4 wheel / weights/v0.1/squeeze.pth"},
                "package_code_sha256": {name: digest(Path(lpips.__file__).parent / name)
                                        for name in ("lpips.py", "pretrained_networks.py", "__init__.py")},
                "input": "FP32 RGB NCHW [0,1], LPIPS normalize=True maps to [-1,1]",
                "spatial_average": True, "lower_is_better": True,
                "not_comparable_as_identical_metric": "LPIPS-AlexNet / LPIPS-VGG use different trunks"}
    return metric, identity


@torch.inference_mode()
def lpips_frames(metric, prediction, truth, batch_size):
    values = []
    for start in range(0, len(truth), batch_size):
        a = torch.from_numpy(np.ascontiguousarray(prediction[start:start + batch_size].transpose(0, 3, 1, 2)))
        b = torch.from_numpy(np.ascontiguousarray(truth[start:start + batch_size].transpose(0, 3, 1, 2)))
        result = metric(a, b, normalize=True).reshape(-1).numpy().astype(np.float64)
        if not np.isfinite(result).all():
            raise RuntimeError("Nonfinite LPIPS metric")
        values.extend(result.tolist())
    return values


def metric_sanity(metric):
    """Identity, symmetry and changed-image checks validate the metric pipeline."""
    image = np.random.default_rng(17).random((1, 64, 64, 3), dtype=np.float32)
    changed = 1 - image
    identical = lpips_frames(metric, image, image, 1)[0]
    forward = lpips_frames(metric, image, changed, 1)[0]
    reverse = lpips_frames(metric, changed, image, 1)[0]
    same_ssim = ssim_rgb(image[0], image[0])
    other_ssim = ssim_rgb(image[0], changed[0])
    if abs(identical) > 1e-6 or forward <= 0 or not math.isclose(forward, reverse, abs_tol=1e-6):
        raise AssertionError("LPIPS sanity check failed")
    if abs(same_ssim - 1) > 1e-10 or other_ssim >= same_ssim:
        raise AssertionError("SSIM sanity check failed")
    return {"passed": True, "scope": "synthetic identity/symmetry checks only; no model quality claim",
            "LPIPS_identical": identical, "LPIPS_changed": forward,
            "LPIPS_symmetry_abs_error": abs(forward - reverse),
            "SSIM_identical": same_ssim, "SSIM_changed": other_ssim}


def summarize(windows):
    result = {}
    for split in ("train", "val"):
        selected = [w for w in windows if w["split"] == split]
        result[split] = {"windows": len(selected), "routes": len({w["route"] for w in selected}),
                         "future_frames": sum(w["future_frames"] for w in selected), "methods": {}}
        if not selected:
            continue
        for method in METHODS:
            values = [w["methods"][method] for w in selected]
            result[split]["methods"][method] = {
                "LPIPS_squeeze_window_mean": float(np.mean([v["LPIPS_squeeze_mean"] for v in values])),
                "SSIM_rgb_gaussian11_window_mean": float(np.mean([v["SSIM_rgb_gaussian11_mean"] for v in values])),
                "LPIPS_squeeze_frame_mean": float(np.mean([x for v in values for x in v["LPIPS_squeeze_per_frame"]])),
                "SSIM_rgb_gaussian11_frame_mean": float(np.mean([x for v in values for x in v["SSIM_rgb_gaussian11_per_frame"]]))}
        result[split]["paired_uve_minus_base_window_mean"] = {
            "LPIPS_squeeze": float(np.mean([w["methods"]["uve"]["LPIPS_squeeze_mean"] -
                                            w["methods"]["base"]["LPIPS_squeeze_mean"] for w in selected])),
            "SSIM_rgb_gaussian11": float(np.mean([w["methods"]["uve"]["SSIM_rgb_gaussian11_mean"] -
                                                  w["methods"]["base"]["SSIM_rgb_gaussian11_mean"] for w in selected]))}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--deps", type=Path, default=ROOT / ".deps/miniworld")
    parser.add_argument("--float-range", choices=("0_1", "neg1_1"))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--self-check", action="store_true", help="Verify metric setup without prediction files")
    args = parser.parse_args()
    if min(args.threads, args.batch_size) < 1:
        raise ValueError("threads and batch size must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    metric, identity = load_metric(args.deps.resolve())
    checks = metric_sanity(metric)
    report = {"status": "complete", "created_utc": datetime.now(timezone.utc).isoformat(),
              "command": shlex.join([sys.executable, *sys.argv]), "device": "cpu",
              "environment": {"python": platform.python_version(),
                              "versions": {p: version(p) for p in ("torch", "torchvision", "numpy", "scipy", "lpips")}},
              "metric": identity, "SSIM": {"name": "SSIM_RGB_Gaussian11", "window": [11, 11], "sigma": 1.5,
              "gaussian_truncate": 3.5, "covariance": "population", "data_range": 1,
              "K1": .01, "K2": .03, "border": "exclude 5 pixels on all sides", "channels": "RGB mean",
              "higher_is_better": True}, "sanity": checks, "script_sha256": digest(__file__)}
    if args.self_check:
        report["elapsed_s"] = time.monotonic() - start
        if args.output:
            save_json(args.output, report)
        print(json.dumps(report, ensure_ascii=False, allow_nan=False))
        return
    if args.evaluation is None:
        parser.error("--evaluation is required unless --self-check is used")
    manifest_path = args.manifest or args.evaluation.parent / "data-pilot/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "complete":
        raise ValueError("Evaluation manifest must be complete")
    rows = manifest["samples"]
    lookup = {r["sample_id"]: r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("Duplicate sample IDs in manifest")
    files = sorted(args.evaluation.glob("*-frames.npz"))
    if not files:
        raise ValueError("No lossless *-frames.npz predictions found")
    windows = []
    seen = set()
    for file in files:
        sample_id = file.name[:-len("-frames.npz")]
        if sample_id not in lookup or sample_id in seen:
            raise ValueError(f"Unknown or duplicate sample_id {sample_id}")
        seen.add(sample_id)
        record = lookup[sample_id]
        if record["split"] not in ("train", "val"):
            raise ValueError("Unsupported manifest split")
        with np.load(file, allow_pickle=False) as saved:
            missing = set(("truth", *METHODS)) - set(saved.files)
            if missing:
                raise ValueError(f"Missing frame arrays in {file}: {missing}")
            arrays = {key: rgb01(saved[key], args.float_range) for key in ("truth", *METHODS)}
            source_dtypes = {key: str(saved[key].dtype) for key in arrays}
        truth = arrays["truth"]
        if any(value.shape != truth.shape for value in arrays.values()):
            raise ValueError(f"Mismatched method/target shapes in {file}")
        if not np.array_equal(arrays["repeat_current"], np.broadcast_to(truth[:1], truth.shape)):
            raise ValueError("repeat_current must repeat only the observed truth[0] frame")
        expected_frames = int(manifest["contract"]["video_frames"])
        if len(truth) != expected_frames:
            raise ValueError(f"Expected {expected_frames} raw RGB frames, received {len(truth)}")
        window = {"sample_id": sample_id, "split": record["split"], "route": record["route"],
                  "frames_file": str(file.resolve()), "frames_sha256": digest(file), "source_dtypes": source_dtypes,
                  "image_hw": list(truth.shape[1:3]), "future_frames": len(truth) - 1,
                  "evaluated_frame_indices": list(range(1, len(truth))), "methods": {}}
        for method in METHODS:
            lp = lpips_frames(metric, arrays[method][1:], truth[1:], args.batch_size)
            ss = [ssim_rgb(a, b) for a, b in zip(arrays[method][1:], truth[1:])]
            if not np.isfinite(ss).all():
                raise RuntimeError("Nonfinite SSIM metric")
            window["methods"][method] = {"LPIPS_squeeze_mean": float(np.mean(lp)),
                                          "SSIM_rgb_gaussian11_mean": float(np.mean(ss)),
                                          "LPIPS_squeeze_per_frame": lp, "SSIM_rgb_gaussian11_per_frame": ss}
        windows.append(window)
        print(json.dumps({"evaluated": sample_id, "split": record["split"], "future_frames": len(truth) - 1}), flush=True)
    report.update({"manifest": str(manifest_path.resolve()), "manifest_sha256": digest(manifest_path),
                   "scope": "lossless saved RGB only; observed frame0 excluded; no target-conditioned inference is performed here",
                   "aggregation": "average future frames per window; average windows within each split; frame means also reported",
                   "coverage": {"evaluated_windows": len(windows), "manifest_windows": len(rows),
                                "missing_manifest_ids": sorted(set(lookup) - seen)},
                   "aggregate": summarize(windows), "windows": windows,
                   "limitations": "Pilot subset; training windows are in-sample. No significance or FSD-equivalence claim.",
                   "elapsed_s": time.monotonic() - start})
    output = args.output or args.evaluation / "perceptual.json"
    save_json(output, report)
    print(json.dumps({"saved": str(output), "aggregate": report["aggregate"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
