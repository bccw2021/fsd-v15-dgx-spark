"""Run a bounded, real-data Depth Pro 2 + MiniWorld single-camera pilot.

Stages are separately restartable. This trains only a new conditioning adapter;
it does not claim driving competence, mean-flow distillation or Tesla parity.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from miniworld_runtime import (BASE, VAE, ROOT, setup, environment, sha256,
                               load_model, condition_for, write_json)


def sync():
    torch.cuda.synchronize()


def load_samples(run):
    index = json.loads((run / "cache/index.json").read_text())
    samples = []
    for row in index["samples"]:
        path = run / "cache" / row["file"]
        if sha256(path) != row["sha256"]:
            raise ValueError(f"Cache hash mismatch: {path}")
        sample = torch.load(path, map_location="cpu", weights_only=True)
        if any(sample[key] != row[key] for key in ("sample_id", "split", "route")):
            raise ValueError(f"Cache identity mismatch: {path}")
        samples.append(sample)
    return index, samples


def prepare(args):
    from depthpro2_streaming_uve import StreamingDepthPro2UVE
    from miniworld.vae.codec import load_wan22_vae, vae_encode
    run = args.run
    manifest_path = run / "data-pilot/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    output = run / "cache"
    output.mkdir(exist_ok=True)
    if (output / "index.json").exists():
        raise FileExistsError("Feature cache exists; use another experiment directory")
    uve = StreamingDepthPro2UVE()
    rows, cached, timings = [], [], []
    for item in manifest["samples"]:
        path = manifest_path.parent / item["file"]
        if sha256(path) != item["sha256"]:
            raise ValueError(f"Data hash mismatch: {path}")
        with np.load(path) as data:
            history, times = data["history_rgb"], data["history_timestamp_s"]
            rgb, k = data["rgb"], data["intrinsic"]
            if not np.array_equal(history[-1], rgb[0]) or times.max() != item["cutoff_timestamp_s"]:
                raise ValueError("Observation cutoff mismatch")
            uve.reset(item["sample_id"])
            outputs = []
            for frame, stamp in zip(history, times):
                sync()
                start = time.perf_counter()
                prediction = uve.step(frame, float(stamp), item["sample_id"], float(k[0, 0]))
                sync()
                timings.append(time.perf_counter() - start)
                outputs.append(prediction["features"].cpu())
            sample = {"sample_id": item["sample_id"], "split": item["split"],
                      "route": item["route"], "source_sha256": item["sha256"],
                      "rgb": torch.from_numpy(rgb.copy()), "intrinsic": torch.from_numpy(k.copy()),
                      "history_timestamp_s": torch.from_numpy(times.copy()),
                      "cutoff_timestamp_s": item["cutoff_timestamp_s"],
                      "uve_features": torch.stack(outputs),
                      "depth_m": prediction["depth_m"].cpu(),
                      "history_speed_mps": torch.from_numpy(data["history_speed_mps"].copy()),
                      "future_xy_m": torch.from_numpy(data["future_xy_m"].copy()),
                      "future_dt_s": torch.from_numpy(data["future_dt_s"].copy()),
                      "can_cv_xy_m": torch.from_numpy(data["can_cv_xy_m"].copy())}
            cached.append(sample)
            print(f"UVE {item['sample_id']} feature={list(sample['uve_features'].shape)}", flush=True)
    signature = uve.signature()
    del prediction, outputs, uve
    gc.collect()
    torch.cuda.empty_cache()
    vae = load_wan22_vae({"vae_checkpoint": str(VAE)})
    first_latent_errors = []
    for sample in cached:
        video = sample["rgb"].to("cuda").permute(3, 0, 1, 2)[None].float() / 127.5 - 1
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            latents = vae_encode(vae, video)
            # Explicit single-image encode is the ONLY image-latent input.
            seed = vae_encode(vae, video[:, :, :1])
        error = (latents[:, :, :1] - seed).abs().max().item()
        first_latent_errors.append(error)
        if error > 0.02:
            raise RuntimeError(f"VAE observed latent is not causal: max error {error}")
        sample["target_latents"] = latents.cpu().float()
        sample["initial_latent"] = seed.cpu().float()
        file = sample["sample_id"] + ".pt"
        torch.save(sample, output / file)
        rows.append({"file": file, "sha256": sha256(output / file),
                     "sample_id": sample["sample_id"], "split": sample["split"], "route": sample["route"]})
        print(f"VAE {file}: {list(latents.shape)}, seed_error={error:g}", flush=True)
    Image.fromarray(cached[0]["rgb"][0].numpy()).save(run / "initial.png")
    write_json(output / "index.json", {"samples": rows, "environment": environment(),
               "manifest_sha256": sha256(manifest_path), "uve_signature": signature,
               "vae_sha256": sha256(VAE), "uve_frame_seconds": timings,
               "vae_seed_max_abs_errors": first_latent_errors,
               "conditioning": "last causal UVE feature repeated; static camera-attached rays; no future pose",
               "depth_training": "frozen original weights, no new supervision",
               "video_training": "labels only; observed initial latent encoded separately"})


def flow_loss(net, sample, condition, seed, timestep_shift=2.667):
    """One observed latent, independent noisy chunks; upstream clean-noise sign."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    target = sample["target_latents"].to("cuda")
    noise = torch.randn(target.shape, generator=generator, device="cuda")
    b, _, t, _, _ = target.shape
    chunk_t = torch.sigmoid(torch.randn((b, (t + 1) // 2), generator=generator, device="cuda"))
    chunk_t = timestep_shift * chunk_t / (1 + (timestep_shift - 1) * chunk_t)
    frame_t = chunk_t.repeat_interleave(2, dim=1)[:, :t]
    frame_t[:, 0] = 0
    z = (1 - frame_t[:, None, :, None, None]) * target + frame_t[:, None, :, None, None] * noise
    z[:, :, :1] = sample["initial_latent"].to("cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = net(z, frame_t, condition, temporal_causal=True, chunk_size=2,
                   cond_drop=torch.zeros(b, dtype=torch.bool, device="cuda"))
    return ((pred[:, :, 1:].float() - (target - noise)[:, :, 1:]) ** 2).mean()


@torch.no_grad()
def fixed_losses(net, samples, conditions):
    net.eval()
    return [float(flow_loss(net, sample, cond, 10000 + idx))
            for idx, (sample, cond) in enumerate(zip(samples, conditions))]


def train(args):
    from miniworld_conditioned import inject_uve_conditioner
    index, samples = load_samples(args.run)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    shape = samples[0]["target_latents"].shape
    denoiser, info = load_model(shape[2], shape[3] * 16, shape[4] * 16)
    adapter = inject_uve_conditioner(denoiser)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=0.01)
    conditions = [condition_for(s) for s in samples]
    train_ids = [i for i, s in enumerate(samples) if s["split"] == "train"]
    if not train_ids:
        raise ValueError("No training windows")
    model_hash = sha256(BASE)
    config = {"model": info, "seed": args.seed, "learning_rate": args.lr,
              "adapter_bottleneck": 64, "optimizer": "AdamW", "weight_decay": 0.01,
              "base_sha256": model_hash, "cache_index_sha256": sha256(args.run / "cache/index.json"),
              "conditioning": "last causal feature repeated with static camera-attached query rays",
              "batch_size": 1, "clean_context_latents": 1, "train_time_shift": 2.667,
              "train_scope": "UVE conditioning adapter only; frozen MiniWorld, VAE, Depth Pro 2"}
    config["code_sha256"] = {name: sha256(ROOT / name) for name in (
        "scripts/miniworld_runtime.py", "scripts/run_miniworld_single.py",
        "scripts/miniworld_conditioned.py", "scripts/miniworld_sequential.py",
        "source/MiniWorld/miniworld/miniworld.py", "source/MiniWorld/miniworld/denoiser.py")}
    start_step = 0
    out = args.run / "training"
    out.mkdir(exist_ok=True)
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Resume configuration or data provenance mismatch")
        adapter.load_state_dict(state["adapter"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
    elif (out / "checkpoint.pt").exists():
        raise FileExistsError("Existing experiment requires explicit --resume")
    before = fixed_losses(denoiser.net, samples, conditions)
    history = []
    denoiser.net.train()
    sync()
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for step in range(start_step, args.steps):
        idx = train_ids[step % len(train_ids)]
        optimizer.zero_grad(set_to_none=True)
        loss = flow_loss(denoiser.net, samples[idx], conditions[idx], args.seed + 1 + step)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite flow loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        row = {"step": step + 1, "sample_id": samples[idx]["sample_id"], "loss": loss.item(),
               "gradient_norm": float(norm)}
        history.append(row)
        if (step + 1) % 5 == 0 or step == start_step:
            print(json.dumps(row), flush=True)
        if (step + 1) % 20 == 0 or step + 1 == args.steps:
            state = {"adapter": adapter.state_dict(), "optimizer": optimizer.state_dict(),
                     "config": config, "step": step + 1, "epoch": (step + 1) / len(train_ids),
                     "resume_start_step": start_step, "rng_policy": "per-step seed=seed+1+step; round-robin data",
                     "torch_rng_state": torch.get_rng_state(), "cuda_rng_state": torch.cuda.get_rng_state()}
            torch.save(state, out / "checkpoint.tmp.pt")
            (out / "checkpoint.tmp.pt").replace(out / "checkpoint.pt")
    sync()
    elapsed = time.perf_counter() - start
    after = fixed_losses(denoiser.net, samples, conditions)
    report = {"environment": environment(), "config": config, "resume_start_step": start_step,
              "completed_step": args.steps, "elapsed_seconds": elapsed,
              "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
              "trainable_parameters": sum(p.numel() for p in adapter.parameters()),
              "fixed_loss_rows": [{"sample_id": s["sample_id"], "split": s["split"], "before": a, "after": b}
                                  for s, a, b in zip(samples, before, after)], "steps": history,
              "checkpoint_sha256": sha256(out / "checkpoint.pt")}
    write_json(out / f"report-{start_step}-{args.steps}.json", report)


def pixel_metrics(pred, truth):
    # Equal window/frame weighting, initial observed frame excluded.
    mse = ((pred[1:].float() - truth[1:].float()) / 255).square().mean((1, 2, 3))
    return {"psnr_db": float((-10 * torch.log10(mse.clamp_min(1e-12))).mean()),
            "mae_rgb_255": float((pred[1:].float() - truth[1:].float()).abs().mean())}


def save_video(path, video):
    import av
    with av.open(str(path), mode="w") as output:
        stream = output.add_stream("libx264", rate=10)
        stream.width, stream.height = video.shape[2], video.shape[1]
        stream.pix_fmt = "yuv420p"
        for frame in video.numpy():
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)


def evaluate(args):
    from miniworld_conditioned import inject_uve_conditioner
    from miniworld_sequential import sample_sequential
    from miniworld.vae.codec import load_wan22_vae, StreamingVAEDecoder
    _, samples = load_samples(args.run)
    state = torch.load(args.run / "training/checkpoint.pt", map_location="cpu", weights_only=True)
    if state["config"]["base_sha256"] != sha256(BASE) or state["config"]["cache_index_sha256"] != sha256(args.run / "cache/index.json"):
        raise ValueError("Evaluation provenance mismatch")
    shape = samples[0]["target_latents"].shape
    denoiser, info = load_model(shape[2], shape[3] * 16, shape[4] * 16, checkpointing=False)
    adapter = inject_uve_conditioner(denoiser)
    adapter.load_state_dict(state["adapter"], strict=True)
    denoiser.eval()
    vae = load_wan22_vae({"vae_checkpoint": str(VAE)})
    out = args.run / f"evaluation-{args.sampling_steps}steps"
    out.mkdir(exist_ok=True)
    rows = []
    selected = [s for s in samples if s["split"] == "val"] + [next(s for s in samples if s["split"] == "train")]
    for i, sample in enumerate(selected):
        truth = sample["rgb"]
        predictions = {"truth": truth, "repeat_current": truth[:1].expand_as(truth)}
        for mode in ("base", "uve"):
            condition = condition_for(sample, include_uve=mode == "uve")
            seed = sample["initial_latent"].to("cuda")
            noise = torch.randn(shape, generator=torch.Generator(device="cuda").manual_seed(args.seed + i), device="cuda")
            decoder = StreamingVAEDecoder(vae)
            decoded, decode_seconds = [], []
            def on_chunk(latent, record):
                sync()
                started = time.perf_counter()
                decoded.append(decoder.step(latent))
                sync()
                decode_seconds.append(time.perf_counter() - started)
            decoder.begin()
            torch.cuda.reset_peak_memory_stats()
            sync()
            start = time.perf_counter()
            try:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    result = sample_sequential(denoiser.net, seed, condition,
                               steps=args.sampling_steps, noise=noise, timestep_shift=denoiser.timestep_shift,
                               cfg_scale=1.0, on_chunk=on_chunk)
            finally:
                decoder.end()
            sync()
            elapsed = time.perf_counter() - start
            rgb = torch.cat(decoded, dim=2)[0].permute(1, 2, 3, 0).clamp(-1, 1)
            pred = ((rgb + 1) * 127.5).round().byte().cpu()
            if pred.shape != truth.shape:
                raise RuntimeError(f"Decoded shape {pred.shape} != target {truth.shape}")
            predictions[mode] = pred
            row = {"sample_id": sample["sample_id"], "split": sample["split"], "mode": mode,
                   **pixel_metrics(pred, truth), "denoise_and_decode_seconds": elapsed,
                   "generated_fps": 8 / elapsed, "decode_chunk_seconds": decode_seconds,
                   "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(), "sampler": result.metadata}
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "sampler"}), flush=True)
        for mode, prediction in predictions.items():
            save_video(out / f"{sample['sample_id']}-{mode}.mp4", prediction)
        np.savez_compressed(out / f"{sample['sample_id']}-frames.npz",
                            **{key: value.numpy() for key, value in predictions.items()})
        rows.append({"sample_id": sample["sample_id"], "split": sample["split"], "mode": "repeat_current",
                     **pixel_metrics(predictions["repeat_current"], truth)})
        tile_w, tile_h = 448, 256
        sheet = Image.new("RGB", (tile_w * 3, (tile_h + 24) * 4), "#161a20")
        draw = ImageDraw.Draw(sheet)
        for y, (mode, prediction) in enumerate(predictions.items()):
            for x, frame in enumerate((0, 4, 8)):
                sheet.paste(Image.fromarray(prediction[frame].numpy()), (x * tile_w, y * (tile_h + 24) + 24))
                draw.text((x * tile_w + 8, y * (tile_h + 24) + 5), f"{mode} | t={frame/10:.1f}s", fill="white")
        sheet.save(out / f"{sample['sample_id']}-comparison.jpg", quality=92)
    write_json(out / "report.json", {"environment": environment(), "checkpoint_sha256": sha256(args.run / "training/checkpoint.pt"),
               "sampling_steps": args.sampling_steps, "rows": rows, "seed": args.seed,
               "evaluation_scope": "2 held-out windows on one route; one train sanity window; excludes first RGB from metrics",
               "timing_scope": "sampler+causal VAE decode, excludes UVE/seed encode/loading/video I/O; co-tenant GPU",
               "lpips": "not measured in this report", "model": info})


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("stage", choices=("prepare", "train", "evaluate"))
    parser.add_argument("--run", type=Path, default=ROOT / "runs/miniworld-single-20261207")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--sampling-steps", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.steps < 1 or args.sampling_steps < 1:
        parser.error("step counts must be positive")
    setup()
    {"prepare": prepare, "train": train, "evaluate": evaluate}[args.stage](args)


if __name__ == "__main__":
    main()
