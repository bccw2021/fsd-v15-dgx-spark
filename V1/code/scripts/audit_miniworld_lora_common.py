"""Independent CPU audit primitives; never imports training/evaluation runners."""
from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import math
import random
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def resolve(path):
    path = Path(path)
    if str(path).startswith("/work/"):
        return ROOT / path.relative_to("/work")
    return path if path.is_absolute() else ROOT / path


class Checks:
    def __init__(self): self.count = 0
    def __call__(self, value, message):
        if not value: raise AssertionError(message)
        self.count += 1


def code_hashes(mapping, check):
    for name, checksum in mapping.items():
        check(digest(resolve(name)) == checksum, f"Source bytes changed: {name}")


def training_ancestry(path, expected_base, forbidden_days, check, seen=None):
    """Reconstruct inherited training dates from hash-bound manifests, not claims."""
    path = resolve(path).resolve(); seen = set() if seen is None else set(seen)
    check(str(path) not in seen and len(seen) < 16, "Cyclic/deep training ancestry")
    seen.add(str(path))
    state = torch.load(path, map_location="cpu", weights_only=True); config = state["config"]
    check(config["base_sha256"] == expected_base, "Ancestor pretrained-base mismatch")
    code_hashes(config["code_sha256"], check)
    directory = resolve(config["data_run"]) if "data_run" in config else path.parent.parent
    candidates = [directory / "data/manifest.json", directory / "data-complete/manifest.json"]
    matches = [p for p in candidates if p.exists() and digest(p) == config["manifest_sha256"]]
    check(bool(matches), "Ancestor training manifest missing/changed")
    manifest = json.loads(matches[0].read_text())
    check(manifest.get("status") == "complete", "Ancestor data incomplete")
    check(digest(directory / "cache/index.json") == config["cache_index_sha256"], "Ancestor cache index changed")
    rows = [r for r in manifest["samples"] if r["eval_partition"] == "train"]
    windows = config["windows"]
    expected_train_windows = windows["train"] if isinstance(windows, dict) else windows
    check(len(rows) == expected_train_windows, "Ancestor training-window claim differs")
    days = {r["recording_day"] for r in rows}
    check(bool(days) and not days & set(forbidden_days), "Ancestor training dates overlap held-out dates")
    ancestors = []
    warm = config.get("warm_start")
    if warm:
        check(digest(resolve(warm["path"])) == warm["sha256"], "Ancestor warm-start bytes changed")
        parent = training_ancestry(warm["path"], expected_base, forbidden_days, check, seen)
        days.update(parent["training_recording_days"])
        ancestors = [parent["checkpoint"], *parent["ancestors"]]
    if "training_recording_days" in config:
        check(sorted(days) == config["training_recording_days"], "Claimed training days differ from ancestry")
    return {"checkpoint": {"path": str(path), "sha256": digest(path), "step": state["step"]},
            "training_recording_days": sorted(days), "ancestors": ancestors}


def check_log(records, ids, config, start, end, check):
    check([r["step"] for r in records] == list(range(start + 1, end + 1)), "Missing/duplicate/out-of-order logged step")
    permutations = {}
    for ordinal, row in enumerate(records, start):
        epoch, offset = divmod(ordinal, len(ids))
        if epoch not in permutations:
            rng = np.random.default_rng(np.random.SeedSequence([config["seed"], epoch]))
            permutations[epoch] = rng.permutation(len(ids)).tolist()
        check(row["sample_id"] == ids[permutations[epoch][offset]], f"Sample order differs at {ordinal+1}")
        tasks = (["original_joint"] if config["loss_kind"] == "original" else
                 [0, 1] if config["task_policy"] == "both" else [ordinal % 2])
        check(row["context_tasks"] == tasks and row["loss_kind"] == config["loss_kind"], "Loss/task schedule differs")
        for key in ("loss", "gradient_norm", "elapsed_seconds"):
            check(math.isfinite(row[key]) and row[key] >= 0, f"Invalid {key} at {ordinal+1}")
        if ordinal > start:
            check(row["elapsed_seconds"] > records[ordinal-start-1]["elapsed_seconds"], "Nonmonotonic interval time")


def parameter_shapes(config):
    shapes = {"feature_norm.weight": (384,), "feature_norm.bias": (384,),
              "input_proj.weight": (64, 385, 1, 1), "input_proj.bias": (64,),
              "output_proj.weight": (6912, 64, 1, 1), "output_proj.bias": (6912,)}
    rank = config["lora_rank"]; lora = {}
    for index in range(56):
        lora[f"adapters.target_{index:03d}.A"] = (rank, 1152)
        lora[f"adapters.target_{index:03d}.B"] = (3456 if index % 2 == 0 else 1152, rank)
    return shapes, lora


def lora_contract(config):
    return {"schema": "miniworld-attention-lora-v1", "rank": config["lora_rank"], "alpha": config["lora_alpha"],
            "scaling": config["lora_alpha"] / config["lora_rank"],
            "targets": [f"blocks.{i}.attn.{field}" for i in range(28) for field in ("qkv", "proj")],
            "dropout": 0., "merged": False, "base_weights_mutated": False,
            "initialization": "A=Kaiming uniform; B=zero",
            "state_policy": "Unmerged only; retain original frozen base weights"}


def state_delta(current, previous):
    return sum(float((current[k].double() - previous[k].double()).square().sum()) for k in current) ** .5


def restore_cpu_rng(state, check):
    cpu = state["torch_rng_state"]; cuda = state["cuda_rng_state"]
    check(cpu.dtype == torch.uint8 and cpu.ndim == 1, "Invalid CPU RNG tensor")
    local = torch.Generator(device="cpu"); local.set_state(cpu)
    check(torch.equal(local.get_state(), cpu), "CPU RNG restore failed")
    check(cuda.dtype == torch.uint8 and tuple(cuda.shape) == (16,), "Invalid CUDA RNG format")
    prng = random.Random(); prng.setstate(state["python_rng_state"])
    check(prng.getstate() == state["python_rng_state"], "Python RNG restore failed")
    saved = state["numpy_rng_state"]; nrng = np.random.RandomState()
    nrng.set_state((saved["name"], np.asarray(saved["keys"], dtype=np.uint32), saved["position"], saved["has_gauss"], saved["cached_gaussian"]))
    restored = nrng.get_state()
    check(restored[0] == saved["name"] and restored[1].tolist() == saved["keys"] and
          restored[2:] == (saved["position"], saved["has_gauss"], saved["cached_gaussian"]), "NumPy RNG restore failed")


def paired_rows(rows, sample_ids, modes, check):
    lookup = {(r["sample_id"], r["mode"]): r for r in rows}
    expected = {(sid, mode) for sid in sample_ids for mode in modes}
    check(len(lookup) == len(rows) and set(lookup) == expected, "Missing/duplicate paired evaluation row")
    for sid in sample_ids:
        noise = {lookup[sid, mode].get("noise_sha256") for mode in modes if mode != "repeat_current"}
        check(len(noise) == 1 and None not in noise, "Unpaired candidate/baseline Gaussian noise")
    return lookup


def route_statistics(rows, candidates, draws=10000, seed=17):
    """Paired route-cluster percentile bootstrap, preserving windows and modes."""
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows: grouped[row["mode"]][row["route"]].append(row)
    modes = sorted(grouped); routes = sorted(grouped[modes[0]])
    if any(sorted(grouped[mode]) != routes for mode in modes): raise ValueError("Unpaired route coverage")
    per_route = {mode: {route: {metric: float(np.mean([r[metric] for r in grouped[mode][route]]))
                              for metric in ("lpips", "ssim", "psnr_db")} for route in routes} for mode in modes}
    summary = {mode: {metric: float(np.mean([per_route[mode][route][metric] for route in routes]))
                     for metric in ("lpips", "ssim", "psnr_db")} for mode in modes}
    rng = np.random.default_rng(seed); indices = rng.integers(0, len(routes), size=(draws, len(routes)))
    comparisons = {}
    for candidate in candidates:
        comparisons[candidate] = {}
        for baseline in ("repeat_current", "incumbent", "frozen_base"):
            metrics = {}
            for metric in ("lpips", "ssim", "psnr_db"):
                delta = np.array([per_route[candidate][r][metric] - per_route[baseline][r][metric] for r in routes])
                sampled = delta[indices].mean(axis=1); low, high = np.quantile(sampled, [.025, .975])
                metrics[metric] = {"candidate_minus_baseline": float(delta.mean()), "route_bootstrap_95pct": [float(low), float(high)],
                                   "per_route_delta": dict(zip(routes, delta.tolist())),
                                   "improved_routes": int(np.sum(delta < 0 if metric == "lpips" else delta > 0))}
            comparisons[candidate][baseline] = metrics
    return {"route_means": per_route, "summary": summary, "comparisons": comparisons,
            "bootstrap": {"unit": "whole route; all paired modes/windows retained", "routes": len(routes),
                          "draws": draws, "seed": seed, "interval": "paired percentile 95%", "delta": "candidate minus baseline",
                          "limitation": "Development tuning; a small route count and repeated candidate selection prevent independent-test or population-generalization claims"}}
