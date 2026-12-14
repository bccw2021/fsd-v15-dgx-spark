"""V2 在线路径的 Wan 2.2 解码精度与耗时对照。

只测解码。潜码由与线上相同的路径生成一次（day / pan_left / seed 17 / cache 臂，
61 帧内部潜码），所有变体共用同一份潜码和同一份权重，逐像素对照。

变体：
  current              运行时现状：fp32 权重 + autocast bf16（与 run() 完全一致）
  fp32_no_autocast     显式 fp32，关闭 autocast
  bf16_weights         权重转 bf16，关闭 autocast
  bf16_channels_last   权重转 bf16 + channels_last_3d，关闭 autocast

用法（容器内）：
    python -m V2.atlas_views.probe_decode_precision

输出：runs/v2-decode-precision/result.json
"""
from __future__ import annotations

import contextlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from .inputs import ROOT, observations
from .geometry import path
from .schedule import options, initial_noise, sample
from .runtime import Engine, digest, save, local

OUT = ROOT / "runs" / "v2-decode-precision"
REPS = 3


def build(dtype, channels_last):
    from miniworld.vae.codec import load_wan22_vae
    from miniworld_runtime import VAE

    vae = load_wan22_vae({"vae_checkpoint": str(VAE)})
    vae.model.to(device="cuda", dtype=dtype)
    if channels_last:
        # 整模型套 channels_last_3d 会撞上 4 维卷积，只给 3 维卷积设格式。
        seen3d = seen2d = 0
        for module in vae.model.modules():
            if isinstance(module, torch.nn.Conv3d):
                module.to(memory_format=torch.channels_last_3d)
                seen3d += 1
            elif isinstance(module, torch.nn.Conv2d):
                module.to(memory_format=torch.channels_last)
                seen2d += 1
        print(f"channels_last: conv3d={seen3d} conv2d={seen2d}", flush=True)
    vae.model.eval().requires_grad_(False)
    return vae


@torch.inference_mode()
def decode(vae, z, autocast, input_dtype=None):
    """与 runtime.Engine.decode 相同的循环，autocast 区域也相同。"""
    if input_dtype is not None:
        z = z.to(input_dtype)
    frames = []
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if autocast else contextlib.nullcontext()
    with ctx:
        vae.decode_stream_begin()
        try:
            for offset in range(0, z.shape[2], 2):
                y = vae.model.decode_stream_step(z[:, :, offset:offset + 2]).float()
                frames.append(y)
        finally:
            vae.decode_stream_end()
    y = torch.cat(frames, 2)[0].permute(1, 2, 3, 0)
    return ((y.clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()


def timed(vae, z, autocast, input_dtype=None):
    torch.cuda.synchronize()
    begin = time.perf_counter()
    rgb = decode(vae, z, autocast, input_dtype)
    torch.cuda.synchronize()
    return rgb, time.perf_counter() - begin


def compare(reference, other):
    a = reference.astype(np.int16)
    b = other.astype(np.int16)
    delta = np.abs(a - b)
    return {
        "max_channel_delta": int(delta.max()),
        "mean_abs_delta": float(delta.mean()),
        "equal_pixel_fraction": float((delta.max(axis=-1) == 0).mean()),
        "exact": bool(delta.max() == 0),
    }


@torch.inference_mode()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    engine = Engine()
    torch.manual_seed(17)

    obs = observations("day")
    poses = path("pan_left", 61)
    start, e, f, d = engine.encode(obs)
    cond, _ = engine.condition(obs, poses, e, f, d)
    noise = initial_noise(17, (61 - 1) // 4 + 1, "cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z, trace = sample(engine.model, start, cond, noise, options("cache", online=False))
    z = z.detach()
    print("latents", tuple(z.shape), digest(z)[:12], flush=True)

    variants = (
        ("current", None, None, True),
        ("channels_last_autocast", torch.float32, True, True),
        ("fp32_no_autocast", torch.float32, False, False),
    )

    rows = []
    reference = None
    for name, dtype, channels_last, autocast in variants:
        if dtype is None:
            vae = engine.vae          # 运行时加载出来的那一份
        else:
            vae = build(dtype, channels_last)
        input_dtype = None if dtype in (None, torch.float32) else dtype
        rgb, cold = timed(vae, z, autocast, input_dtype)          # 预热一轮
        times = []
        for _ in range(REPS):
            out, seconds = timed(vae, z, autocast, input_dtype)
            times.append(seconds)
        if reference is None:
            reference = out
        np.savez_compressed(OUT / f"{name}.npz", rgb=out)
        row = {
            "variant": name,
            "dtype": str(dtype) if dtype is not None else "runtime",
            "channels_last": bool(channels_last),
            "autocast": bool(autocast),
            "cold_s": cold,
            "reps_s": times,
            "median_s": float(np.median(times)),
            "peak_GiB": torch.cuda.max_memory_allocated() / 2 ** 30,
            "pixels": compare(reference, out),
        }
        rows.append(row)
        print(f"{name:22s} median {row['median_s']:.3f}s  "
              f"max_delta {row['pixels']['max_channel_delta']}  "
              f"exact {row['pixels']['exact']}", flush=True)
        if vae is not engine.vae:
            del vae
            torch.cuda.empty_cache()

    baseline = rows[0]["median_s"]
    for row in rows:
        row["speedup_vs_current"] = baseline / row["median_s"]

    save(OUT / "result.json", {
        "case": "day / pan_left / seed 17 / cache arm / 61 frames",
        "latent_shape": list(z.shape),
        "latent_sha": digest(z),
        "trace": {k: trace[k] for k in ("steps", "chunk", "delay", "cfg", "clean", "correction", "forwards")
                  if k in trace},
        "reps": REPS,
        "timing_scope": "整个 decode()：含 CUDA 同步、全部解码步和转 uint8 上 CPU；不含模型加载与采样",
        "provenance": engine.provenance,
        "variants": rows,
    })
    print("saved", local(OUT / "result.json"))


if __name__ == "__main__":
    sys.exit(main())
