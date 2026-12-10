"""Dev-only checkpoint selection, then paired held-out MiniWorld evaluation.

The full fixed-identity pose convention is retained in every arm. In the
upstream RE10K coordinate convention it implies no inter-frame camera motion;
this pretrained static-camera bias is an explicit limitation of the study.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from measure_miniworld_perceptual import load_metric, lpips_frames, metric_sanity, rgb01, save_json, ssim_rgb
from miniworld_experiment_condition import condition_for_expanded, deterministic_donors, feature_diagnostics
from miniworld_runtime import ROOT, BASE, VAE, environment, load_model, setup, sha256
from run_miniworld_single import save_video

STEPS = (250, 500, 1000)
MODES = ("repeat_current", "base", "correct", "wrong", "zero")
LATENT_FRAMES = 3
SOURCE_FILES = ("scripts/evaluate_miniworld_expanded.py", "scripts/miniworld_experiment_condition.py",
                "scripts/miniworld_conditioned.py", "scripts/miniworld_sequential.py",
                "scripts/miniworld_runtime.py", "scripts/measure_miniworld_perceptual.py",
                "source/MiniWorld/miniworld/miniworld.py", "source/MiniWorld/miniworld/denoiser.py",
                "source/MiniWorld/miniworld/vae/codec.py")


def sample_seed(sample_id, seed):
    """Order-independent, checkpoint-independent common Gaussian-noise seed."""
    return int.from_bytes(hashlib.sha256(f"miniworld-expanded:{seed}:{sample_id}".encode()).digest()[:8], "big") % (2**63 - 1)


def tensor_digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def read_inventory(run):
    manifest_path, index_path = run / "data-complete/manifest.json", run / "cache/index.json"
    manifest = json.loads(manifest_path.read_text())
    index = json.loads(index_path.read_text())
    if manifest.get("status") != "complete":
        raise ValueError("Data manifest is incomplete")
    manifest_hash, index_hash = sha256(manifest_path), sha256(index_path)
    plan_hash = sha256(run / "experiment-plan.json")
    if index.get("manifest_sha256") != manifest_hash:
        raise ValueError("Feature-cache manifest identity mismatch")
    data_rows = {row["sample_id"]: row for row in manifest["samples"]}
    cache_rows = {row["sample_id"]: row for row in index["samples"]}
    if len(data_rows) != len(manifest["samples"]) or len(cache_rows) != len(index["samples"]):
        raise ValueError("Duplicate sample identities")
    if set(data_rows) != set(cache_rows):
        raise ValueError("Data/cache coverage mismatch")
    days, routes = {}, {}
    for sample_id, row in data_rows.items():
        part = row["eval_partition"]
        if part not in ("train", "dev", "test"):
            raise ValueError("Unknown evaluation partition")
        expected_split = "train" if part == "train" else "val"
        if row["split"] != expected_split:
            raise ValueError("Data partition/source split mismatch")
        cache = cache_rows[sample_id]
        if any(cache[key] != row[key] for key in ("sample_id", "route", "split")):
            raise ValueError("Cache/data identity mismatch")
        day = row.get("recording_day", row["route"].split("|")[-1][:10])
        for mapping, identity in ((days, day), (routes, row["route"])):
            if identity in mapping and mapping[identity] != part:
                raise ValueError("Recording day or route crosses partitions")
            mapping[identity] = part
    for part in ("dev", "test"):
        if not any(row["eval_partition"] == part for row in data_rows.values()):
            raise ValueError(f"Missing {part} inventory")
    return {"manifest_sha256": manifest_hash, "cache_index_sha256": index_hash, "experiment_plan_sha256": plan_hash,
            "manifest_path": str(manifest_path), "index_path": str(index_path),
            "data_rows": data_rows, "cache_rows": cache_rows, "day_disjoint_partitions": True}


def load_partition_samples(run, inventory, partitions):
    """Deserialize only requested partitions; select passes {'dev'} exclusively."""
    samples = []
    for sample_id, row in sorted(inventory["data_rows"].items()):
        if row["eval_partition"] not in partitions:
            continue
        cached = inventory["cache_rows"][sample_id]
        path = run / "cache" / cached["file"]
        if sha256(path) != cached["sha256"]:
            raise ValueError(f"Cache content hash mismatch: {path}")
        sample = torch.load(path, map_location="cpu", weights_only=True)
        if any(sample[key] != row[key] for key in ("sample_id", "route", "split")):
            raise ValueError("Deserialized sample identity mismatch")
        if sample.get("source_sha256") != row["sha256"]:
            raise ValueError("Cached sample source identity mismatch")
        for name in ("partition", "eval_partition"):
            if name in sample and sample[name] != row["eval_partition"]:
                raise ValueError("Cached partition conflicts with data manifest")
            sample[name] = row["eval_partition"]
        day = row.get("recording_day", row["route"].split("|")[-1][:10])
        if "recording_day" in sample and sample["recording_day"] != day:
            raise ValueError("Cached recording day conflicts with data manifest")
        sample["recording_day"] = day
        if tuple(sample["initial_latent"].shape) != (1, 48, 1, 16, 28):
            raise ValueError("Experiment requires observed latent [1,48,1,16,28]")
        if tuple(sample["rgb"].shape) != (9, 256, 448, 3) or sample["rgb"].dtype != torch.uint8:
            raise ValueError("Experiment requires uint8 RGB [9,256,448,3]")
        samples.append(sample)
    return sorted(samples, key=lambda s: (s["partition"], s["sample_id"]))


def score_prediction(metric, prediction, truth):
    a, b = rgb01(prediction), rgb01(truth)
    if a.shape != b.shape:
        raise ValueError("Prediction and truth dimensions differ")
    # Frame zero is the observed seed, never part of future-quality metrics.
    mse = np.square(a[1:].astype(np.float64) - b[1:]).mean((1, 2, 3))
    psnr = -10 * np.log10(np.maximum(mse, 1e-12))
    lp = lpips_frames(metric, a[1:], b[1:], batch_size=4)
    ss = [ssim_rgb(x, y) for x, y in zip(a[1:], b[1:])]
    return {"psnr_db": float(np.mean(psnr)), "lpips": float(np.mean(lp)), "ssim": float(np.mean(ss)),
            "psnr_db_per_frame": psnr.tolist(), "lpips_per_frame": lp, "ssim_per_frame": ss,
            "evaluated_frame_indices": list(range(1, len(b)))}


def route_equal_lpips(rows):
    by_route = defaultdict(list)
    if not rows or any(row["partition"] != "dev" or row["mode"] != "correct" for row in rows):
        raise ValueError("Checkpoint selection accepts only correct-mode dev rows")
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate dev row during checkpoint selection")
    for row in rows:
        if not np.isfinite(row["lpips"]):
            raise ValueError("Nonfinite dev LPIPS")
        by_route[row["route"]].append(row["lpips"])
    route_means = {route: float(np.mean(values)) for route, values in sorted(by_route.items())}
    return float(np.mean(list(route_means.values()))), route_means


def choose_checkpoint(candidates):
    if tuple(sorted(candidate["step"] for candidate in candidates)) != STEPS:
        raise ValueError("Selection requires exactly the predeclared 250/500/1000 checkpoints")
    return min(candidates, key=lambda row: (row["dev_route_equal_lpips"], row["step"]))


class EvaluationEngine:
    def __init__(self, inventory, seed, sampling_steps):
        from miniworld_conditioned import inject_uve_conditioner
        from miniworld.vae.codec import load_wan22_vae
        self.inventory, self.seed, self.sampling_steps = inventory, seed, sampling_steps
        self.base_hash = sha256(BASE)
        self.model, self.model_info = load_model(LATENT_FRAMES, 256, 448, checkpointing=False)
        self.adapter = inject_uve_conditioner(self.model)
        self.model.eval()
        self.vae = load_wan22_vae({"vae_checkpoint": str(VAE)})
        self.metric, self.metric_identity = load_metric(ROOT / ".deps/miniworld")
        self.metric_sanity = metric_sanity(self.metric)
        self.warmed = False

    def load_checkpoint(self, path, expected_step):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["step"] != expected_step:
            raise ValueError("Checkpoint step identity mismatch")
        expected = {"base_sha256": self.base_hash, "cache_index_sha256": self.inventory["cache_index_sha256"],
                    "manifest_sha256": self.inventory["manifest_sha256"]}
        if any(state["config"].get(key) != value for key, value in expected.items()):
            raise ValueError("Checkpoint base/cache provenance mismatch")
        for name, expected_hash in state["config"].get("code_sha256", {}).items():
            if sha256(ROOT / name) != expected_hash:
                raise ValueError(f"Training/evaluation computation code changed: {name}")
        self.adapter.load_state_dict(state["adapter"], strict=True)
        self.model.eval()
        return {"path": str(path.resolve()), "sha256": sha256(path), "step": expected_step}

    @torch.inference_mode()
    def generate(self, sample, mode, donor=None, steps=None):
        from miniworld_sequential import sample_sequential
        from miniworld.vae.codec import StreamingVAEDecoder
        seed = sample["initial_latent"].to("cuda")
        mode = "none" if mode == "base" else mode
        torch.cuda.synchronize()
        cond_start = time.perf_counter()
        condition = condition_for_expanded(sample, rollout_frames=LATENT_FRAMES, mode=mode, donor=donor)
        torch.cuda.synchronize()
        condition_seconds = time.perf_counter() - cond_start
        noise_seed = sample_seed(sample["sample_id"], self.seed)
        shape = (1, 48, LATENT_FRAMES, *seed.shape[-2:])
        noise = torch.randn(shape, generator=torch.Generator(device="cuda").manual_seed(noise_seed), device="cuda")
        noise_hash, condition_hash = tensor_digest(noise), tensor_digest(condition)
        decoder = StreamingVAEDecoder(self.vae)
        decoded, decode_seconds = [], []
        def on_chunk(latent, record):
            torch.cuda.synchronize()
            started = time.perf_counter()
            decoded.append(decoder.step(latent))
            torch.cuda.synchronize()
            decode_seconds.append(time.perf_counter() - started)
        decoder.begin()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.perf_counter()
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = sample_sequential(self.model.net, seed, condition, steps=steps or self.sampling_steps,
                                          noise=noise, timestep_shift=self.model.timestep_shift,
                                          cfg_scale=1., on_chunk=on_chunk)
        finally:
            decoder.end()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        rgb = torch.cat(decoded, dim=2)[0].permute(1, 2, 3, 0).clamp(-1, 1)
        prediction = ((rgb + 1) * 127.5).round().byte().cpu().numpy()
        if prediction.shape != (9, 256, 448, 3) or not torch.isfinite(result.latents).all():
            raise RuntimeError("Invalid generated video or nonfinite latent")
        timing = {"generation_seconds": elapsed, "condition_seconds": condition_seconds,
                  "decode_chunk_seconds": decode_seconds, "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                  "noise_seed": noise_seed, "noise_sha256": noise_hash, "condition_sha256": condition_hash,
                  "sampler": result.metadata}
        return prediction, result.latents.detach().float().cpu(), timing

    def warmup(self, sample):
        if not self.warmed:
            started = time.perf_counter()
            self.generate(sample, "correct", steps=1)
            self.warmup_seconds = time.perf_counter() - started
            self.warmed = True


def metric_row(engine, sample, mode, prediction, timing):
    started = time.perf_counter()
    metrics = score_prediction(engine.metric, prediction, sample["rgb"].numpy())
    return {"sample_id": sample["sample_id"], "route": sample["route"], "split": sample["split"],
            "partition": sample["partition"], "recording_day": sample["recording_day"], "mode": mode,
            **metrics, **timing, "cpu_metric_seconds": time.perf_counter() - started}


def provenance(args, inventory, engine):
    return {"created_utc": datetime.now(timezone.utc).isoformat(), "command": shlex.join([sys.executable, *sys.argv]),
            "environment": environment(), "manifest_sha256": inventory["manifest_sha256"],
            "cache_index_sha256": inventory["cache_index_sha256"], "base_sha256": engine.base_hash,
            "experiment_plan_sha256": inventory["experiment_plan_sha256"],
            "vae_sha256": sha256(VAE), "source_sha256": {name: sha256(ROOT / name) for name in SOURCE_FILES},
            "sampling_steps": args.sampling_steps, "seed": args.seed, "latent_frames": LATENT_FRAMES,
            "metric": engine.metric_identity, "metric_sanity": engine.metric_sanity,
            "model": engine.model_info, "warmup_seconds": engine.warmup_seconds,
            "timing_scope": "synchronized sampler plus causal VAE decode; excludes UVE, seed encoding, condition building, CPU metrics and file I/O; shared GPU",
            "pose_limitation": "Repeated identity world-to-camera poses imply static camera in the RE10K conditioning convention, despite moving-car targets; motion-prior mismatch is retained in all arms."}


def progress(run, stage, **fields):
    payload = {"stage": stage, "updated_utc": datetime.now(timezone.utc).isoformat(), **fields}
    save_json(run / "evaluation/progress.json", payload)
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def select(args, inventory, samples, engine):
    output = args.run / "selection.json"
    if output.exists():
        raise FileExistsError("Selection already frozen; use the evaluate stage or a new run")
    if not samples or any(sample["partition"] != "dev" for sample in samples):
        raise ValueError("Selection must receive only dev samples")
    candidates = []
    for step in STEPS:
        candidate = engine.load_checkpoint(args.run / f"training/checkpoint-{step}.pt", step)
        engine.warmup(samples[0])
        rows = []
        for index, sample in enumerate(samples):
            prediction, _, timing = engine.generate(sample, "correct")
            rows.append(metric_row(engine, sample, "correct", prediction, timing))
            progress(args.run, "select", checkpoint_step=step, completed_samples=index + 1,
                     expected_samples=len(samples), sample_id=sample["sample_id"])
        mean, routes = route_equal_lpips(rows)
        candidate.update({"dev_route_equal_lpips": mean, "dev_route_lpips": routes, "rows": rows})
        candidates.append(candidate)
        save_json(args.run / f"evaluation/dev-selection-{step}.json", candidate)
    selected = choose_checkpoint(candidates)
    payload = {**provenance(args, inventory, engine), "status": "complete", "stage": "select",
               "selection_rule": "minimum dev route-equal LPIPS-SqueezeNet; tie chooses lower step",
               "predeclared_checkpoint_steps": list(STEPS), "test_used_for_checkpoint_selection": False,
               "selected_checkpoint": {key: selected[key] for key in ("path", "sha256", "step", "dev_route_equal_lpips")},
               "candidates": candidates, "dev_sample_ids": [sample["sample_id"] for sample in samples]}
    save_json(output, payload)
    progress(args.run, "select", status="complete", selected_step=selected["step"], selection_sha256=sha256(output))


def validate_selection(args, inventory, selection):
    if selection.get("status") != "complete" or selection.get("test_used_for_checkpoint_selection") is not False:
        raise ValueError("Checkpoint selection is not a completed dev-only decision")
    for key, value in (("seed", args.seed), ("sampling_steps", args.sampling_steps),
                       ("manifest_sha256", inventory["manifest_sha256"]),
                       ("cache_index_sha256", inventory["cache_index_sha256"]),
                       ("experiment_plan_sha256", inventory["experiment_plan_sha256"])):
        if selection.get(key) != value:
            raise ValueError(f"Selection provenance mismatch: {key}")
    expected_dev = sorted(row["sample_id"] for row in inventory["data_rows"].values() if row["eval_partition"] == "dev")
    if sorted(selection.get("dev_sample_ids", [])) != expected_dev:
        raise ValueError("Selection dev coverage mismatch")
    for candidate in selection["candidates"]:
        rows = candidate["rows"]
        if sorted(row["sample_id"] for row in rows) != expected_dev:
            raise ValueError("Candidate dev coverage mismatch")
        if any(row["route"] != inventory["data_rows"][row["sample_id"]]["route"] for row in rows):
            raise ValueError("Candidate dev route identity mismatch")
        score, _ = route_equal_lpips(rows)
        if score != candidate["dev_route_equal_lpips"]:
            raise ValueError("Saved dev aggregate mismatch")
    best = choose_checkpoint(selection["candidates"])
    selected = selection["selected_checkpoint"]
    if any(selected[key] != best[key] for key in ("path", "sha256", "step", "dev_route_equal_lpips")):
        raise ValueError("Selected checkpoint does not match dev-only rule")
    path = args.run / f"training/checkpoint-{selected['step']}.pt"
    # Paths may be shown as /work within Docker and as a host path outside it;
    # the hash and predeclared relative filename are the portable identities.
    if sha256(path) != selected["sha256"]:
        raise ValueError("Selected checkpoint hash mismatch")
    if set(selection["source_sha256"]) != set(SOURCE_FILES):
        raise ValueError("Selection computation-source inventory mismatch")
    for name, expected_hash in selection["source_sha256"].items():
        if sha256(ROOT / name) != expected_hash:
            raise ValueError(f"Selection/evaluation code changed: {name}")
    return path, selected["step"]


def save_preview(output, sample, predictions):
    for mode, video in predictions.items():
        save_video(output / f"{sample['sample_id']}-{mode}.mp4", torch.from_numpy(np.ascontiguousarray(video)))
    sheet = Image.new("RGB", (448 * 3, 280 * len(predictions)), "#161a20")
    draw = ImageDraw.Draw(sheet)
    for y, (mode, video) in enumerate(predictions.items()):
        for x, frame in enumerate((0, 4, 8)):
            sheet.paste(Image.fromarray(video[frame]), (x * 448, y * 280 + 24))
            draw.text((x * 448 + 8, y * 280 + 5), f"{mode} | t={frame / 10:.1f}s", fill="white")
    sheet.save(output / f"{sample['sample_id']}-comparison.jpg", quality=92)


def evaluate(args, inventory, samples, engine, selection, checkpoint):
    output = args.run / "evaluation"
    if (output / "metrics.json").exists():
        raise FileExistsError("Held-out evaluation already complete; inspect existing results instead of rerunning")
    checkpoint_info = engine.load_checkpoint(*checkpoint)
    engine.warmup(samples[0])
    donors = deterministic_donors(samples, seed=args.seed)
    lookup = {sample["sample_id"]: sample for sample in samples}
    previews = {part: next(s["sample_id"] for s in samples if s["partition"] == part) for part in ("dev", "test")}
    rows, files, zero_checks = [], [], []
    for index, sample in enumerate(samples):
        sample_id = sample["sample_id"]
        truth = sample["rgb"].numpy()
        predictions = {"truth": truth, "repeat_current": np.broadcast_to(truth[:1], truth.shape).copy()}
        sample_rows = {"repeat_current": metric_row(engine, sample, "repeat_current", predictions["repeat_current"],
                       {"generation_seconds": 0., "noise_seed": sample_seed(sample_id, args.seed)})}
        donor = lookup[donors[sample_id]]
        diagnostics = feature_diagnostics(sample, donor)
        # Rotate arm order by sample to distribute residual cache/temperature
        # effects. All modes still get identical fresh per-sample noise.
        order = ["base", "correct", "wrong", "zero"]
        shift = index % len(order)
        order = order[shift:] + order[:shift]
        check_latents = {}
        for mode in order:
            prediction, latents, timing = engine.generate(sample, mode, donor=donor if mode == "wrong" else None)
            predictions[mode] = prediction
            row = metric_row(engine, sample, mode, prediction, timing)
            row.update({"checkpoint_step": checkpoint_info["step"], "checkpoint_sha256": checkpoint_info["sha256"],
                        "donor_sample_id": donor["sample_id"] if mode == "wrong" else None,
                        "feature_diagnostics": diagnostics, "generation_order": order})
            sample_rows[mode] = row
            if mode in ("base", "zero"):
                check_latents[mode] = latents
        same_latents = torch.equal(check_latents["base"], check_latents["zero"])
        same_rgb = np.array_equal(predictions["base"], predictions["zero"])
        check = {"sample_id": sample_id, "latents_bitwise_equal": same_latents, "rgb_bitwise_equal": same_rgb,
                 "latent_max_abs": float((check_latents["base"] - check_latents["zero"]).abs().max())}
        zero_checks.append(check)
        if not same_latents or not same_rgb:
            save_json(output / "base-zero-failure.json", check)
            raise RuntimeError("Zero validity failed to reproduce the frozen base exactly")
        noise_hashes = {sample_rows[mode]["noise_sha256"] for mode in order}
        if len(noise_hashes) != 1:
            raise RuntimeError("Paired Gaussian noise differed between modes")
        predictions = {name: predictions[name] for name in ("truth", *MODES)}
        file = output / f"{sample_id}-frames.npz"
        np.savez_compressed(file, **predictions)
        if sample_id in previews.values():
            save_preview(output, sample, predictions)
        rows.extend(sample_rows[mode] for mode in MODES)
        files.append({"sample_id": sample_id, "file": file.name, "sha256": sha256(file)})
        save_json(output / "partial-metrics.json", {"status": "partial", "rows": rows, "frames": files})
        progress(args.run, "evaluate", completed_samples=index + 1, expected_samples=len(samples),
                 sample_id=sample_id, partition=sample["partition"])
    report = {**provenance(args, inventory, engine), "status": "complete", "stage": "evaluate",
              "rows": rows, "expected_samples": [{key: s[key] for key in ("sample_id", "route", "partition")} for s in samples],
              "evaluation_contract": {"observed_frame0_excluded": True, "paired_generation_seed": True,
                                      "day_disjoint_partitions": inventory["day_disjoint_partitions"],
                                      "test_used_for_checkpoint_selection": False},
              "selected_checkpoint": checkpoint_info, "selection_sha256": sha256(args.run / "selection.json"),
              "selection_metric": selection["selection_rule"], "donor_mapping": donors,
              "base_zero_checks": zero_checks, "frames": files, "preview_sample_ids": previews,
              "preview_policy": "first sample_id in each partition, fixed before metric evaluation; no best-example selection",
              "repeat_current_timing": "zero by definition: tensor-copy baseline excluded from GPU generation timing"}
    save_json(output / "metrics.json", report)
    progress(args.run, "evaluate", status="complete", rows=len(rows), windows=len(samples))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--stage", choices=("select", "evaluate"), required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--sampling-steps", type=int, default=8)
    args = parser.parse_args()
    if args.seed != 17 or args.sampling_steps != 8:
        parser.error("This predeclared experiment fixes seed=17 and sampling-steps=8; change only in a separately planned run")
    inventory = read_inventory(args.run)
    checkpoint, selection = None, None
    if args.stage == "evaluate":
        selection = json.loads((args.run / "selection.json").read_text())
        checkpoint = validate_selection(args, inventory, selection)
    elif (args.run / "selection.json").exists():
        raise FileExistsError("Dev selection already frozen")
    samples = load_partition_samples(args.run, inventory, {"dev"} if args.stage == "select" else {"dev", "test"})
    (args.run / "evaluation").mkdir(exist_ok=True)
    setup()
    engine = EvaluationEngine(inventory, args.seed, args.sampling_steps)
    if args.stage == "select":
        select(args, inventory, samples, engine)
    else:
        evaluate(args, inventory, samples, engine, selection, checkpoint)


if __name__ == "__main__":
    main()
