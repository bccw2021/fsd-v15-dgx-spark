"""Train and score the offline trajectory head using indexed nuScenes image windows.

The loss supervises only the last prediction time of each four-frame window.
Paths and labels use meters, forward/left axes in the current vehicle frame.
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import random
import shlex
import sys
import tempfile
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from depth_bev_network import DepthBEVNetwork, Grid

CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
           "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
SPLITS = ("train", "val")


def records(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def planar_pose(pose):
    matrix = np.asarray(pose, dtype=np.float64)
    yaw = math.atan2(matrix[1, 0], matrix[0, 0])
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, matrix[0, 3]], [s, c, matrix[1, 3]], [0., 0., 1.]])


class WindowIndex:
    def __init__(self, manifest, image_root):
        self.frames = {}
        scene_split = {}
        self.windows = {split: [] for split in SPLITS}
        self.total = dict.fromkeys(SPLITS, 0)
        self.image_complete = dict.fromkeys(SPLITS, 0)
        self.noncausal = dict.fromkeys(SPLITS, 0)
        self.indexed_scenes = {split: set() for split in SPLITS}
        self.image_complete_scenes = {split: set() for split in SPLITS}
        self.missing_example = dict.fromkeys(SPLITS)
        self.image_paths = {}
        self.bundle = ROOT / "samples" / "surround"
        self.image_root = image_root
        for frame in records(manifest / "frames.jsonl.gz"):
            token, scene, split = frame["token"], frame["scene_token"], frame["split"]
            if token in self.frames or split not in SPLITS or scene_split.setdefault(scene, split) != split:
                raise ValueError(f"Duplicate frame, invalid split, or shared train/val scene: {token}")
            self.frames[token] = frame

        windows_seen = set()
        for window in records(manifest / "windows.jsonl.gz"):
            split, scene, token = window["split"], window["scene_token"], window["token"]
            history, future = window["history"], window["future"]
            if (scene_split.get(scene) != split or token in windows_seen or len(history) != 4
                    or len(future) != 8 or history[-1] != token):
                raise ValueError(f"Invalid window identity, split, or length: {token}")
            windows_seen.add(token)
            frames = [self.frames[key] for key in history + future]
            times = [frame["timestamp_us"] for frame in frames]
            if any(frame["scene_token"] != scene for frame in frames) or any(
                    later <= earlier for earlier, later in zip(times, times[1:])):
                raise ValueError(f"Window crosses scenes or contains nonmonotonic times: {token}")
            if any(not 350_000 <= later - earlier <= 650_000
                   for earlier, later in zip(times, times[1:])):
                raise ValueError(f"Window contains a time gap outside 0.35–0.65 seconds: {token}")
            labels = np.asarray(window["future_xy_m"])
            if labels.shape != (8, 2) or not np.isfinite(labels).all():
                raise ValueError(f"Invalid trajectory label: {token}")
            future_dt = (np.array(times[4:]) - times[3]) / 1e6
            if not np.allclose(future_dt, window["future_dt_s"], rtol=0, atol=1e-5):
                raise ValueError(f"Future time offsets disagree with frame times: {token}")
            causal = all(frame["cameras"][name]["timestamp_us"] <= frame["timestamp_us"]
                         for frame in frames[:4] for name in CAMERAS)
            if window.get("causal_images", causal) != causal:
                raise ValueError(f"Exposure timestamps disagree with causal_images: {token}")
            self.noncausal[split] += int(not causal)
            self.total[split] += 1
            self.indexed_scenes[split].add(scene)
            missing = None
            for frame in frames[:4]:
                for cam in CAMERAS:
                    relative = frame["cameras"][cam]["path"]
                    if self.resolve_image(relative) is None:
                        missing = relative
                        break
                if missing:
                    break
            if missing:
                if self.missing_example[split] is None:
                    self.missing_example[split] = missing
            else:
                self.image_complete[split] += 1
                self.image_complete_scenes[split].add(scene)
                if causal:
                    self.windows[split].append(window)

    def resolve_image(self, relative):
        if relative not in self.image_paths:
            image = self.image_root / relative
            if not image.is_file():
                image = self.bundle / Path(relative).name
            self.image_paths[relative] = image if image.is_file() else None
        return self.image_paths[relative]

    def coverage(self):
        return {split: {"indexed": self.total[split], "complete": len(self.windows[split]),
                        "image_complete": self.image_complete[split], "noncausal": self.noncausal[split],
                        "indexed_scenes": len(self.indexed_scenes[split]),
                        "image_complete_scenes": len(self.image_complete_scenes[split]),
                        "complete_scenes": len({w["scene_token"] for w in self.windows[split]}),
                        "example_missing": self.missing_example[split]} for split in SPLITS}


def read_camera(path, camera, height, width):
    """Resize a complete native-resolution view, carrying the pixel centers into its K."""
    with Image.open(path) as image:
        sx, sy = width / image.width, height / image.height
        rgb = image.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
        pixels = np.asarray(rgb).transpose(2, 0, 1)
    resize = np.array([[sx, 0., (sx - 1) / 2], [0., sy, (sy - 1) / 2], [0., 0., 1.]])
    return pixels, resize @ camera["intrinsic"], camera["vehicle_from_camera"]


class TrajectoryData(Dataset):
    def __init__(self, index, split, image_size, limit=None):
        self.index = index
        self.windows = index.windows[split][:limit]
        self.height, self.width = image_size
        if not self.windows:
            raise ValueError(f"No complete {split} windows. Check JPEGs under --image-root and exposure times.")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        window = self.windows[index]
        frames = [self.index.frames[token] for token in window["history"]]
        rgb = np.empty((4, 6, 3, self.height, self.width), dtype=np.uint8)
        intrinsics = np.empty((4, 6, 3, 3), dtype=np.float32)
        extrinsics = np.empty((4, 6, 4, 4), dtype=np.float32)
        warps = np.empty((4, 3, 3), dtype=np.float32)
        conditions = np.zeros((4, 5), dtype=np.float32)
        conditions[:, 3] = 1.0  # No contemporaneous navigation command in nuScenes.
        previous = None
        for t, frame in enumerate(frames):
            pose = planar_pose(frame["global_from_vehicle"])
            warps[t] = np.eye(3) if t == 0 else np.linalg.solve(previous, pose)
            previous = pose
            conditions[t, 4] = frame["speed_mps"]
            for v, name in enumerate(CAMERAS):
                cam = frame["cameras"][name]
                path = self.index.resolve_image(cam["path"])
                rgb[t, v], intrinsics[t, v], extrinsics[t, v] = read_camera(
                    path, cam, self.height, self.width)
        target = np.asarray(window["future_xy_m"], dtype=np.float32)
        # Both paths are scored on the exact same labeled windows and future timestamps.
        a, b = frames[-2:]
        past_pose = planar_pose(a["global_from_vehicle"])
        current_pose = planar_pose(b["global_from_vehicle"])
        dt_s = (b["timestamp_us"] - a["timestamp_us"]) / 1e6
        global_velocity = (current_pose[:2, 2] - past_pose[:2, 2]) / dt_s
        velocity = current_pose[:2, :2].T @ global_velocity
        baseline = np.asarray(window["future_dt_s"], dtype=np.float64)[:, None] * velocity
        return tuple(torch.from_numpy(x) for x in (
            rgb, intrinsics, extrinsics, warps, conditions, target, baseline.astype(np.float32)))


def trajectory_loss(paths, scores, target):
    errors = torch.linalg.vector_norm(paths - target.unsqueeze(1), dim=-1)
    best = errors.mean(dim=-1).detach().argmin(dim=-1)
    sample = torch.arange(len(paths), device=paths.device)
    return F.smooth_l1_loss(paths[sample, best], target) + F.cross_entropy(scores, best)


def selected_errors(paths, scores, target):
    selected = paths[torch.arange(len(paths), device=paths.device), scores.argmax(-1)]
    return torch.linalg.vector_norm(selected - target, dim=-1)


def oracle_errors(paths, target):
    """Coverage diagnostics only: use ground truth to choose the best candidate.

    FDE-at-minADE follows the candidate minimizing ADE; minFDE may use another.
    Neither diagnostic changes the model's score-based top-1 selection.
    """
    errors = torch.linalg.vector_norm(paths - target.unsqueeze(1), dim=-1)
    best = errors.mean(-1).argmin(-1)
    return errors[torch.arange(len(paths), device=paths.device), best], errors[:, :, -1].min(-1).values


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    distortion_sum, terminal_sum, loss_sum, count = 0., 0., 0., 0
    cv_distortion_sum, cv_terminal_sum = 0., 0.
    oracle_ade_sum, oracle_fde_at_ade_sum, oracle_fde_sum = 0., 0., 0.
    with torch.set_grad_enabled(training):
        for batch in loader:
            rgb, k, extrinsic, warps, conditions, target, baseline = (x.to(device) for x in batch)
            out = model(rgb.float().div_(255.), k, extrinsic, warps, conditions)
            paths, scores = out["paths_m"][:, -1], out["path_logits"][:, -1]
            loss = trajectory_loss(paths, scores, target)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite trajectory loss")
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()
            errors = selected_errors(paths.detach(), scores.detach(), target)
            distortion_sum += errors.mean(1).sum().item()
            terminal_sum += errors[:, -1].sum().item()
            best_errors, best_fde = oracle_errors(paths.detach(), target)
            oracle_ade_sum += best_errors.mean(1).sum().item()
            oracle_fde_at_ade_sum += best_errors[:, -1].sum().item()
            oracle_fde_sum += best_fde.sum().item()
            cv_errors = torch.linalg.vector_norm(baseline - target, dim=-1)
            cv_distortion_sum += cv_errors.mean(1).sum().item()
            cv_terminal_sum += cv_errors[:, -1].sum().item()
            loss_sum += loss.item() * len(target)
            count += len(target)
    if count == 0:
        raise ValueError("Cannot score an empty loader")
    return {"windows": count, "loss": loss_sum / count, "top1_ADE_m": distortion_sum / count,
            "top1_FDE_m": terminal_sum / count, "same_windows_CV_ADE_m": cv_distortion_sum / count,
            "same_windows_CV_FDE_m": cv_terminal_sum / count,
            "oracle_minADE_m": oracle_ade_sum / count,
            "oracle_FDE_at_minADE_m": oracle_fde_at_ade_sum / count,
            "oracle_minFDE_m": oracle_fde_sum / count}


def run_record(args, dataset, device, start_epoch):
    """Save enough provenance to identify the data, code and runtime of a run."""
    files = [args.manifest_dir / name for name in ("frames.jsonl.gz", "windows.jsonl.gz")]
    files += [Path(__file__), ROOT / "depth_bev_network.py", ROOT / "depthpro2_reference_depth.py"]
    tokens = [w["token"] for w in dataset.windows]
    dependencies = {}
    for name in ("torch", "torchvision", "numpy", "pillow", "timm", "huggingface-hub", "safetensors"):
        try:
            dependencies[name] = version(name)
        except PackageNotFoundError:
            dependencies[name] = None
    return {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "command": shlex.join([sys.executable, *sys.argv]),
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "python": platform.python_version(), "cuda": torch.version.cuda,
        "dependencies": dependencies,
        "manifest_dir": str(args.manifest_dir.resolve()), "image_root": str(args.image_root.resolve()),
        "sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "windows": len(tokens), "scenes": len({w["scene_token"] for w in dataset.windows}),
        "window_tokens_sha256": hashlib.sha256("\n".join(tokens).encode()).hexdigest(),
        "window_tokens": tokens, "start_epoch": start_epoch,
        "resumed_from_epoch": start_epoch if getattr(args, "resume", False) else None,
        "batch_size": args.batch_size, "workers": args.workers,
    }


def atomic_save(state, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        name = tmp.name
    try:
        torch.save(state, name)
        os.replace(name, destination)
    finally:
        Path(name).unlink(missing_ok=True)


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="action", required=True)
    for action in ("inventory", "train", "evaluate"):
        sub = subs.add_parser(action)
        sub.add_argument("--manifest-dir", type=Path, default=ROOT / "data")
        sub.add_argument("--image-root", type=Path, required=True,
                         help="nuScenes root containing samples/CAM_FRONT/... native resolution JPEGs")
        if action != "inventory":
            sub.add_argument("--checkpoint", type=Path, required=True)
            sub.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:N")
            sub.add_argument("--batch-size", type=int, default=1)
            sub.add_argument("--workers", type=int, default=0)
            sub.add_argument("--limit", type=int, help="Use only first N complete windows of selected split")
        if action == "train":
            sub.add_argument("--epochs", type=int, default=1, help="Number of additional epochs this call")
            sub.add_argument("--lr", type=float, default=1e-4)
            sub.add_argument("--seed", type=int, default=17)
            sub.add_argument("--resume", action="store_true")
            sub.add_argument("--apple-encoder", action="store_true", help="Use packaged frozen Depth Pro 2-S")
            sub.add_argument("--image-size", nargs=2, type=int, default=(256, 448), metavar=("H", "W"))
            sub.add_argument("--grid-cell-m", type=float, choices=(0.5, 1., 2.), default=0.5)
    return cli


def main():
    args = parser().parse_args()
    index = WindowIndex(args.manifest_dir, args.image_root)
    print(json.dumps({"coverage": index.coverage()}), flush=True)
    if args.action == "inventory":
        return
    training = args.action == "train"
    if args.batch_size < 1 or args.workers < 0 or (args.limit is not None and args.limit < 1):
        raise ValueError("Batch size and window limit must be positive; workers must be nonnegative")
    if training and args.epochs < 1:
        raise ValueError("Epoch count must be positive")
    state = None
    if not training or args.resume:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        config = state["config"]
    else:
        if args.checkpoint.exists():
            raise FileExistsError("Checkpoint exists. Select a new checkpoint path or use --resume")
        config = {"image_size": list(args.image_size), "grid_cell_m": args.grid_cell_m,
                  "apple_encoder": args.apple_encoder, "seed": args.seed}
    if any(v < 16 or v % 16 for v in config["image_size"]):
        raise ValueError("Image dimensions must be positive multiples of 16")
    dataset = TrajectoryData(index, "train" if training else "val", config["image_size"], args.limit)
    scenes = {w["scene_token"] for w in dataset.windows}
    previous_scenes = set(state["training_scenes"]) if state is not None else set()
    if not training and scenes.intersection(previous_scenes):
        raise ValueError("Evaluation scene was used for training this checkpoint")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA but no CUDA device is available")
    seed = config["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    cell = config["grid_cell_m"]
    grid = Grid(cell=cell, rows=round(80 / cell), cols=round(64 / cell))
    model = DepthBEVNetwork(grid=grid, apple_encoder=config["apple_encoder"]).to(device)
    if state is not None:
        model.load_state_dict(state["model"])
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr) if training else None
    epoch = state["epoch"] if state is not None else 0
    if training and state is not None:
        optimizer.load_state_dict(state["optimizer"])
    provenance = run_record(args, dataset, device, epoch)
    print(json.dumps({"run": {key: value for key, value in provenance.items()
                              if key != "window_tokens"}}), flush=True)
    loader_rng = torch.Generator()
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=training, num_workers=args.workers,
                        generator=loader_rng)
    for _ in range(args.epochs if training else 1):
        if training:
            epoch += 1
        loader_rng.manual_seed(seed + epoch)
        metrics = run_epoch(model, loader, device, optimizer)
        print(json.dumps({"action": args.action, "epoch": epoch, "scenes": len(scenes), **metrics}), flush=True)
        if training:
            atomic_save({"epoch": epoch, "config": config, "training_scenes": sorted(previous_scenes | scenes),
                         "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "training_status": {"trajectory": "trained", "depth_head": "trajectory_loss_only",
                                             "reference_depth_supervision": "not_applied", "display": "untrained"},
                         "training_runs": [*(state.get("training_runs", []) if state else []), provenance]},
                        args.checkpoint)


if __name__ == "__main__":
    main()
