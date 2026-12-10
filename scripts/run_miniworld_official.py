"""Seeded invocation of the pinned upstream sampler, with provenance/timing."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

from miniworld_runtime import ROOT, BASE, VAE, setup, environment, sha256, write_json


class Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/miniworld-single-20261207")
    parser.add_argument("--total-latents", type=int, default=18)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    setup()
    from miniworld.sample import main as upstream_main
    out = args.run / f"official-{args.total_latents}latents-{args.steps}steps"
    out.mkdir(exist_ok=False)
    report = {"environment": environment(), "seed": args.seed, "base_sha256": sha256(BASE),
              "vae_sha256": sha256(VAE), "input_sha256": sha256(args.run / "initial.png"),
              "patches": {str(path.relative_to(ROOT)): sha256(path) for path in (ROOT / "patches").glob("miniworld-*.patch")},
              "scope": "official algorithm with bare-state checkpoint and optional-decord import compatibility only",
              "height": 240, "width": 320, "total_latents": args.total_latents,
              "requested_steps": args.steps, "CFG": 2, "video_fps": 10,
              "source_hashes": {name: sha256(ROOT / "source/MiniWorld/miniworld" / name)
                                for name in ("sample.py", "denoiser.py", "miniworld.py")}}
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    argv = ["miniworld.sample", "--dataset", "re10k", "--init_image", str(args.run / "initial.png"),
            "--custom_camera_trajectory", "static", "--checkpoint", str(BASE), "--vae_checkpoint", str(VAE),
            "--wm_model", "0.5B", "--total_len", str(args.total_latents), "--num_sampling_steps", str(args.steps),
            "--sample_num_videos", "1", "--resize_h", "240", "--resize_w", "320", "--benchmark_stream_timing",
            "--save_fps", "10", "--sample_dir", str(out)]
    report["upstream_argv"] = argv
    original_argv = sys.argv
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    try:
        sys.argv = argv
        with (out / "console.log").open("w") as stream, contextlib.redirect_stdout(Tee(sys.stdout, stream)):
            upstream_main()
        report["status"] = "complete"
        report["timing"] = [json.loads(line) for line in (out / "throughput_timing.jsonl").read_text().splitlines()]
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = repr(exc)
        raise
    finally:
        sys.argv = original_argv
        report["wall_seconds_including_loading_and_video_save"] = time.perf_counter() - started
        report["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
        write_json(out / "run.json", report)


if __name__ == "__main__":
    main()
