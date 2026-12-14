"""采样前向与 Wan 解码能否在 GB10 上并发执行。

只测并发本身，不改任何产物。用一个真实的 MiniWorld 前向和一次真实的解码步，
分别在单流和双流下计时，判断重叠是否值得改造 runtime.run()。

用法（容器内）：
    python -m V2.atlas_views.probe_overlap

输出：runs/v2-decode-precision/overlap.json
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from .inputs import ROOT, observations
from .geometry import path
from .schedule import options, initial_noise, sample
from .runtime import Engine, digest, save, local

OUT = ROOT / "runs" / "v2-decode-precision"


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.inference_mode()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    engine = Engine()
    model = engine.model
    net = model.net
    vae = engine.vae

    obs = observations("day")
    poses = path("pan_left", 61)
    start, e, f, d = engine.encode(obs)
    cond, _ = engine.condition(obs, poses, e, f, d)
    noise = initial_noise(17, (61 - 1) // 4 + 1, "cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z, trace = sample(model, start, cond, noise, options("cache", online=False))
    z = z.detach()

    u = z[:, :, 0:2].clone()
    y = cond[:, 0:2].clone()
    t = torch.zeros((1, 2), device="cuda", dtype=z.dtype)
    depth = net.depth

    def forward_once():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            net.forward_with_cache(u, t, y, past_kv_list=[None] * depth,
                                   current_position_offset=0, return_kv=False,
                                   chunk_size=2, cond_drop=None)

    def decode_once():
        vae.decode_stream_begin()
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for offset in range(0, 2, 2):
                    vae.model.decode_stream_step(z[:, :, offset:offset + 2])
        finally:
            vae.decode_stream_end()

    def timeit(fn, reps=3):
        fn()
        torch.cuda.synchronize()
        out = []
        for _ in range(reps):
            begin = stamp()
            fn()
            out.append(stamp() - begin)
        return out

    seq_forward = timeit(forward_once)
    seq_decode = timeit(decode_once)

    stream = torch.cuda.Stream()
    def both():
        current = torch.cuda.current_stream()
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            decode_once()
        forward_once()
        current.wait_stream(stream)

    # 交替先启动哪一个，排除固定顺序带来的偏差。
    concurrent = timeit(both)
    concurrent_rev = timeit(both)

    def med(x):
        return float(np.median(x))

    fwd, dec = med(seq_forward), med(seq_decode)
    con = med(concurrent + concurrent_rev)
    result = {
        "case": "day / pan_left / seed 17 / cache arm / 61 frames",
        "latent_sha": digest(z),
        "forward_s": seq_forward,
        "decode_one_step_s": seq_decode,
        "concurrent_s": concurrent + concurrent_rev,
        "median": {"forward": fwd, "decode": dec, "concurrent": con},
        "sum_s": fwd + dec,
        "max_s": max(fwd, dec),
        "overlap_fraction": float((fwd + dec - con) / min(fwd, dec)),
        "note": "overlap_fraction 为被隐藏掉的工作量占较小一侧的比例；接近 0 表示并发无收益，接近 1 表示完全隐藏。",
    }
    save(OUT / "overlap.json", result)
    print(json.dumps(result["median"], ensure_ascii=False))
    print(f"sum {result['sum_s']:.3f}s  max {result['max_s']:.3f}s  "
          f"concurrent {con:.3f}s  overlap {result['overlap_fraction']:.2f}")
    print("saved", local(OUT / "overlap.json"))


if __name__ == "__main__":
    main()
