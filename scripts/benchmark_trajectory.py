"""Measure full-window CUDA execution on synthetic inputs, never driving accuracy."""
import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from depth_bev_network import DepthBEVNetwork
from train_trajectory import trajectory_loss


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--apple-encoder", action="store_true")
    cli.add_argument("--iterations", type=int, default=3)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.iterations < 1:
        cli.error("iterations must be positive")
    if not torch.cuda.is_available():
        cli.error("CUDA is required for this benchmark")
    if args.output.exists():
        cli.error("output exists; choose a new experiment file")
    torch.manual_seed(17)
    device = torch.device("cuda")
    model = DepthBEVNetwork(apple_encoder=args.apple_encoder).to(device)
    rgb = torch.rand(1, 4, 6, 3, 256, 448, device=device)
    k = torch.tensor([[448., 0., 223.5], [0., 448., 127.5], [0., 0., 1.]], device=device)
    intrinsic = k.expand(1, 4, 6, 3, 3)
    front = torch.tensor([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]], device=device)
    poses = torch.eye(4, device=device).repeat(1, 4, 6, 1, 1)
    for camera in range(6):
        angle = camera * math.pi / 3
        c, s = math.cos(angle), math.sin(angle)
        rotation = torch.tensor([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]], device=device)
        poses[:, :, camera, :3, :3] = rotation @ front
    poses[..., 2, 3] = 1.5
    motion = torch.eye(3, device=device).repeat(1, 4, 1, 1)
    motion[:, 1:, 0, 2] = 1.
    condition = torch.tensor([0., 0., 0., 1., 2.], device=device).expand(1, 4, 5)
    target = torch.stack((torch.arange(1., 9., device=device), torch.zeros(8, device=device)), -1)[None]
    inputs = (rgb, intrinsic, poses, motion, condition)

    def measure(step):
        step()  # Warm up kernels and allocator; excluded from timing.
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        timings = []
        for _ in range(args.iterations):
            start = time.perf_counter()
            step()
            torch.cuda.synchronize()
            timings.append(time.perf_counter() - start)
        return {"seconds_per_window": timings, "median_seconds_per_window": statistics.median(timings),
                "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20,
                "peak_reserved_MiB": torch.cuda.max_memory_reserved() / 2**20}

    @torch.inference_mode()
    def infer():
        output = model(*inputs)
        if not all(torch.isfinite(t).all() for t in output.values()):
            raise ValueError("Nonfinite output")

    model.eval()
    inference = measure(infer)
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)

    def train():
        optimizer.zero_grad(set_to_none=True)
        output = model(*inputs)
        loss = trajectory_loss(output["paths_m"][:, -1], output["path_logits"][:, -1], target)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()

    training = measure(train)
    report = {"purpose": "synthetic CUDA execution and memory check; no accuracy claim or checkpoint",
              "seed": 17, "input_shape": list(rgb.shape), "dtype": str(rgb.dtype),
              "apple_encoder": args.apple_encoder, "gpu": torch.cuda.get_device_name(),
              "torch": str(torch.__version__), "cuda": torch.version.cuda,
              "warmup_steps_per_mode": 1, "measured_steps_per_mode": args.iterations,
              "parameters": sum(p.numel() for p in model.parameters()),
              "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
              "inference": inference, "trajectory_training": training,
              "timing_scope": "Full 4-frame/6-camera window, including finite checks; excludes loading JPEGs, model construction and host-to-device transfer. Peak memory is PyTorch allocator only."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
