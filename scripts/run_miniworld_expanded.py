"""Prepare and train the predeclared expanded single-camera experiment."""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from miniworld_runtime import ROOT, BASE, VAE, environment, setup, sha256, write_json, load_model
from run_miniworld_single import flow_loss, sync


def manifest_for(run):
    path = run / "data-complete/manifest.json"
    manifest = json.loads(path.read_text())
    if manifest["status"] != "complete":
        raise ValueError("Expanded data manifest must be complete")
    rows = manifest["samples"]
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate sample IDs")
    days, routes = {}, {}
    for row in rows:
        p = row["eval_partition"]
        if p not in ("train", "dev", "test") or row["split"] != ("train" if p == "train" else "val"):
            raise ValueError("Invalid partition/split")
        for table, value in ((days, row["recording_day"]), (routes, row["route"])):
            if value in table and table[value] != p:
                raise ValueError("Recording day or route crosses partitions")
            table[value] = p
    counts = dict(Counter(r["eval_partition"] for r in rows))
    route_counts = dict(Counter(routes.values()))
    if counts != {"train": 192, "dev": 16, "test": 16} or route_counts != {"train": 24, "dev": 4, "test": 4}:
        raise ValueError(f"Budget mismatch: {counts}, {route_counts}")
    return path, manifest, counts, route_counts


def sample_order(ids, step, seed):
    """Stable epoch permutation; resuming at a step cannot repeat/skip samples."""
    if not ids or step < 0:
        raise ValueError("Nonempty training IDs and nonnegative step required")
    ids = sorted(ids)
    epoch, position = divmod(step, len(ids))
    # A local RNG is independent of model noise and evaluation activity.
    permutation = np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(len(ids))
    return ids[int(permutation[position])]


def prepare(args):
    from depthpro2_streaming_uve import StreamingDepthPro2UVE
    from miniworld.vae.codec import load_wan22_vae, vae_encode
    path, manifest, counts, routes = manifest_for(args.run)
    output = args.run / "cache"
    output.mkdir(exist_ok=True)
    if (output / "index.json").exists() or list(output.glob("*.pt")):
        raise FileExistsError("Cache already exists; do not silently overwrite an experiment")
    plan = {"status": "predeclared", "manifest_sha256": sha256(path), "windows": counts,
            "routes": routes, "seed": args.seed, "updates": 1000, "checkpoints": [250, 500, 1000],
            "training": "fresh zero-output UVE adapter only; frozen Depth Pro 2, MiniWorld and VAE",
            "optimizer": {"type": "AdamW", "lr": 1e-4, "weight_decay": .01, "batch_size": 1, "gradient_clip": 1.},
            "selection": "minimum equal-route dev LPIPS at 8 sampler steps; earlier step breaks exact ties",
            "test": "final selected checkpoint only; all 16 windows, 4 routes; no test-based selection",
            "controls": ["repeat_current", "base", "correct", "wrong", "zero"],
            "conditioning": "last causal UVE feature repeated; identity world-to-camera pose implies stationary query camera",
            "limitations": ["Stationary query poses mismatch the moving road-video targets", "nominal EON intrinsics", "four test routes only"],
            "speed_gate": "Correct must beat base, wrong and zero on LPIPS and SSIM route-bootstrap intervals, and also beat repeat-current; otherwise no speed optimization",
            "environment": environment()}
    write_json(args.run / "experiment-plan.json", plan)
    uve = StreamingDepthPro2UVE()
    cached, timings = [], []
    for i, item in enumerate(manifest["samples"]):
        data_path = path.parent / item["file"]
        if sha256(data_path) != item["sha256"]:
            raise ValueError(f"Data hash mismatch: {data_path}")
        with np.load(data_path) as data:
            history, times, rgb, k = (data[x] for x in ("history_rgb", "history_timestamp_s", "rgb", "intrinsic"))
            if not np.array_equal(history[-1], rgb[0]) or times.max() != item["cutoff_timestamp_s"]:
                raise ValueError("Observation cutoff mismatch")
            uve.reset(item["sample_id"])
            outputs = []
            for frame, stamp in zip(history, times):
                sync()
                started = time.perf_counter()
                prediction = uve.step(frame, float(stamp), item["sample_id"], float(k[0, 0]))
                sync()
                timings.append(time.perf_counter() - started)
                outputs.append(prediction["features"].cpu())
            sample = {key: item[key] for key in ("sample_id", "split", "route", "recording_day", "eval_partition", "cutoff_timestamp_s")}
            sample.update(source_sha256=item["sha256"], partition=item["eval_partition"],
                          rgb=torch.from_numpy(rgb.copy()), intrinsic=torch.from_numpy(k.copy()),
                          history_timestamp_s=torch.from_numpy(times.copy()), uve_features=torch.stack(outputs),
                          depth_m=prediction["depth_m"].cpu())
            cached.append(sample)
        print(f"UVE {i+1}/{len(manifest['samples'])} {item['sample_id']}", flush=True)
        write_json(args.run / "progress.json", {"stage": "prepare_uve", "completed": i+1, "total": len(manifest['samples'])})
    signature = uve.signature()
    del prediction, outputs, uve
    gc.collect()
    torch.cuda.empty_cache()
    vae = load_wan22_vae({"vae_checkpoint": str(VAE)})
    rows, errors = [], []
    for i, sample in enumerate(cached):
        video = sample["rgb"].to("cuda").permute(3, 0, 1, 2)[None].float() / 127.5 - 1
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            latents, seed = vae_encode(vae, video), vae_encode(vae, video[:, :, :1])
        error = float((latents[:, :, :1] - seed).abs().max())
        if error > .02:
            raise RuntimeError(f"VAE observed seed causality check failed: {error}")
        errors.append(error)
        sample.update(target_latents=latents.cpu().float(), initial_latent=seed.cpu().float())
        file = sample["sample_id"] + ".pt"
        torch.save(sample, output / file)
        rows.append({**{key: sample[key] for key in ("sample_id", "split", "route", "partition", "recording_day")},
                     "file": file, "sha256": sha256(output / file)})
        print(f"VAE {i+1}/{len(cached)} seed_error={error:g}", flush=True)
        write_json(args.run / "progress.json", {"stage": "prepare_vae", "completed": i+1, "total": len(cached)})
    write_json(output / "index.json", {"samples": rows, "environment": environment(), "manifest_sha256": sha256(path),
               "uve_signature": signature, "vae_sha256": sha256(VAE), "uve_frame_seconds": timings,
               "vae_seed_max_abs_errors": errors, "conditioning": plan["conditioning"],
               "depth_training": "frozen original weights; no new depth supervision", "video_training": "future RGB used only as labels"})
    write_json(args.run / "progress.json", {"stage": "cache_complete", "windows": counts})


def train(args):
    from miniworld_conditioned import inject_uve_conditioner
    from miniworld_experiment_condition import condition_for_expanded
    manifest_path, manifest, counts, routes = manifest_for(args.run)
    index = json.loads((args.run / "cache/index.json").read_text())
    if index["manifest_sha256"] != sha256(manifest_path):
        raise ValueError("Cache/data provenance mismatch")
    expected = {r["sample_id"]: r for r in manifest["samples"]}
    if set(expected) != {s["sample_id"] for s in index["samples"]} or len(index["samples"]) != len(expected):
        raise ValueError("Cache sample coverage mismatch")
    training = {}
    for cached in index["samples"]:
        row = expected[cached["sample_id"]]
        if cached["partition"] != row["eval_partition"] or any(cached[k] != row[k] for k in ("route", "split", "recording_day")):
            raise ValueError("Cache index partition/identity mismatch")
        if row["eval_partition"] != "train":
            continue
        cache_path = args.run / "cache" / cached["file"]
        if sha256(cache_path) != cached["sha256"]:
            raise ValueError("Training cache hash mismatch")
        sample = torch.load(cache_path, map_location="cpu", weights_only=True)
        if any(sample[k] != row[k] for k in ("split", "route", "eval_partition", "recording_day")) or sample["source_sha256"] != row["sha256"]:
            raise ValueError("Cache identity/source mismatch")
        if sample["sample_id"] != row["sample_id"] or sample["partition"] != "train":
            raise ValueError("Invalid training sample identity/partition")
        training[sample["sample_id"]] = sample
    # Dev/test tensors are never deserialized by the training stage.
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    denoiser, info = load_model(3, 256, 448, checkpointing=True)
    adapter = inject_uve_conditioner(denoiser)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=1e-4, weight_decay=.01)
    conditions = {key: condition_for_expanded(s, rollout_frames=3) for key, s in training.items()}
    config = {"model": info, "seed": args.seed, "learning_rate": 1e-4, "adapter_bottleneck": 64,
              "optimizer": "AdamW", "weight_decay": .01, "base_sha256": sha256(BASE),
              "cache_index_sha256": sha256(args.run / "cache/index.json"), "manifest_sha256": sha256(manifest_path),
              "plan_sha256": sha256(args.run / "experiment-plan.json"), "windows": counts, "routes": routes,
              "conditioning": "last causal UVE, stationary world-camera identity rays", "batch_size": 1,
              "clean_context_latents": 1, "train_time_shift": 2.667,
              "schedule": "independent logit-normal chunk times; seed latent held clean",
              "train_scope": "UVE adapter only; base, VAE and Depth Pro 2 frozen", "updates": 1000,
              "sample_order": "sorted sample IDs, numpy SeedSequence([seed, epoch]) permutation each epoch"}
    config["code_sha256"] = {name: sha256(ROOT / name) for name in (
        "scripts/run_miniworld_expanded.py", "scripts/run_miniworld_single.py", "scripts/miniworld_runtime.py",
        "scripts/miniworld_conditioned.py", "scripts/miniworld_experiment_condition.py", "scripts/miniworld_sequential.py",
        "source/MiniWorld/miniworld/miniworld.py", "source/MiniWorld/miniworld/denoiser.py")}
    out = args.run / "training"
    out.mkdir(exist_ok=True)
    start_step = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Resume configuration/data/code mismatch")
        adapter.load_state_dict(state["adapter"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
        torch.set_rng_state(state["torch_rng_state"])
        torch.cuda.set_rng_state(state["cuda_rng_state"])
    elif list(out.glob("checkpoint-*.pt")) or list(out.glob("steps-*.jsonl")):
        raise FileExistsError("Existing training requires explicit --resume")
    if not 0 <= start_step < 1000:
        raise ValueError("Resume step must precede the fixed 1000-update budget")
    denoiser.net.train()
    sync()
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    ids = sorted(training)
    with (out / f"steps-{start_step}.jsonl").open("x") as log:
        for step in range(start_step, 1000):
            sample_id = sample_order(ids, step, args.seed)
            optimizer.zero_grad(set_to_none=True)
            loss = flow_loss(denoiser.net, training[sample_id], conditions[sample_id], args.seed + 1 + step)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            row = {"step": step+1, "sample_id": sample_id, "loss": float(loss.detach()), "gradient_norm": float(norm)}
            log.write(json.dumps(row) + "\n")
            log.flush()
            if (step+1) % 25 == 0 or step == start_step:
                print(json.dumps(row), flush=True)
                write_json(args.run / "progress.json", {"stage": "training", "completed": step+1, "total": 1000, "last": row})
            if step+1 in (250, 500, 1000):
                state = {"adapter": adapter.state_dict(), "optimizer": optimizer.state_dict(), "config": config,
                         "step": step+1, "epoch": (step+1) / len(ids), "resume_start_step": start_step,
                         "torch_rng_state": torch.get_rng_state(), "cuda_rng_state": torch.cuda.get_rng_state(),
                         "rng_policy": "per-step flow seed=seed+1+step; local deterministic epoch permutation"}
                target = out / f"checkpoint-{step+1}.pt"
                torch.save(state, target.with_suffix(".tmp.pt"))
                target.with_suffix(".tmp.pt").replace(target)
    sync()
    write_json(out / f"report-{start_step}-1000.json", {"environment": environment(), "config": config,
               "resume_start_step": start_step, "completed_step": 1000, "elapsed_seconds": time.perf_counter()-started,
               "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
               "trainable_parameters": sum(p.numel() for p in adapter.parameters()),
               "checkpoints": [{"step": n, "file": f"checkpoint-{n}.pt", "sha256": sha256(out / f"checkpoint-{n}.pt")} for n in (250, 500, 1000)]})
    write_json(args.run / "progress.json", {"stage": "training_complete", "completed": 1000})


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("stage", choices=("prepare", "train"))
    parser.add_argument("--run", type=Path, default=ROOT / "runs/miniworld-expanded-20261207")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.seed != 17:
        parser.error("This experiment predeclares seed 17; use a separate plan for other seeds")
    setup()
    {"prepare": prepare, "train": train}[args.stage](args)


if __name__ == "__main__":
    main()
