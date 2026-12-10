"""GPU check of the actual trained MiniWorld pilot, not a quality benchmark.

Runs the production BF16 path on one real cached training window. The cached
sequential sampler is compared against complete-prefix recomputation with the
same fixed Gaussian noise, condition tensor, time grid, and observed seed.
This does not compare with the different upstream asynchronous algorithm.

Example (run serially with other GPU experiments):
  docker exec -w /work fsd-miniworld-single-20261207 \
    .venvs/depth/bin/python tests/check_miniworld_pilot.py --sampling-steps 2
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import torch

from miniworld_runtime import BASE, SOURCE, setup, environment, sha256, load_model, condition_for, write_json
from miniworld_conditioned import inject_uve_conditioner
from miniworld_sequential import sample_sequential


def difference(a, b):
    delta = a.float() - b.float()
    return {"max_abs": float(delta.abs().max()), "rms": float(delta.square().mean().sqrt())}


def tensor_sha256(tensor):
    import hashlib
    value = tensor.detach().cpu().contiguous()
    return hashlib.sha256(value.numpy().tobytes()).hexdigest()


@torch.no_grad()
def check(args):
    setup()
    if not torch.cuda.is_available():
        raise RuntimeError("This check requires the actual CUDA/BF16 production environment")
    checkpoint_path = args.run / "training/checkpoint.pt"
    index_path = args.run / "cache/index.json"
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    base_hash, index_hash = sha256(BASE), sha256(index_path)
    if state["config"]["base_sha256"] != base_hash or state["config"]["cache_index_sha256"] != index_hash:
        raise ValueError("Checkpoint base-weight/cache-index provenance mismatch")
    index = json.loads(index_path.read_text())
    row = next((row for row in index["samples"] if row["split"] == "train"), None)
    if row is None:
        raise ValueError("No real training sample in cache index")
    sample_path = args.run / "cache" / row["file"]
    if sha256(sample_path) != row["sha256"]:
        raise ValueError("Cached sample content hash mismatch")
    sample = torch.load(sample_path, map_location="cpu", weights_only=True)
    if any(sample[key] != row[key] for key in ("sample_id", "split", "route")):
        raise ValueError("Cached sample identity mismatch")
    # Future target values are never read: shape fixes the experiment horizon.
    shape = tuple(sample["target_latents"].shape)
    model, model_info = load_model(shape[2], shape[3] * 16, shape[4] * 16, checkpointing=False)
    rays = condition_for(sample, include_uve=False)
    condition = condition_for(sample, include_uve=True)
    initial = sample["initial_latent"].to("cuda")
    noise = torch.randn(shape, generator=torch.Generator(device="cuda").manual_seed(args.seed), device="cuda")
    original_noise, original_initial, original_condition = noise.clone(), initial.clone(), condition.clone()
    zero_input = noise.clone()
    zero_input[:, :, :1] = initial
    zero_t = torch.full((shape[0], shape[2]), 0.5, device="cuda")
    zero_t[:, 0] = 0
    keep = torch.zeros(shape[0], dtype=torch.bool, device="cuda")
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected = model.net(zero_input, zero_t, rays, temporal_causal=True, chunk_size=2, cond_drop=keep)
    adapter = inject_uve_conditioner(model)
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        actual = model.net(zero_input, zero_t, condition, temporal_causal=True, chunk_size=2, cond_drop=keep)
    zero_diff = difference(actual, expected)
    zero_finite = bool(torch.isfinite(expected).all() and torch.isfinite(actual).all())
    zero_identical = bool(torch.equal(actual, expected))
    del actual, expected, zero_input
    adapter.load_state_dict(state["adapter"], strict=True)
    model.eval()
    results = {}
    for label, use_cache in (("cached", True), ("full_prefix", False)):
        torch.cuda.synchronize()
        trial_start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = sample_sequential(model.net, initial, condition, steps=args.sampling_steps,
                                       chunk_size=2, noise=noise, cfg_scale=1.0,
                                       timestep_shift=model.timestep_shift, use_cache=use_cache)
        torch.cuda.synchronize()
        results[label] = {"latents": result.latents.cpu(), "sampler": result.metadata,
                          "seconds": time.perf_counter() - trial_start,
                          "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()}
    a, b = results["cached"]["latents"], results["full_prefix"]["latents"]
    diff = difference(a, b)
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    initial_cpu = original_initial.cpu()
    seeds_identical = bool(torch.equal(a[:, :, :1], initial_cpu) and torch.equal(b[:, :, :1], initial_cpu))
    inputs_unchanged = bool(torch.equal(noise, original_noise) and torch.equal(initial, original_initial) and torch.equal(condition, original_condition))
    passed = zero_finite and zero_identical and finite and seeds_identical and inputs_unchanged and diff["max_abs"] <= args.max_abs_tolerance
    code_paths = [Path(__file__), ROOT / "scripts/miniworld_runtime.py", ROOT / "scripts/miniworld_conditioned.py",
                  ROOT / "scripts/miniworld_sequential.py", SOURCE / "miniworld/miniworld.py"]
    report = {"status": "passed" if passed else "failed", "created_utc": datetime.now(timezone.utc).isoformat(),
              "command": shlex.join([sys.executable, *sys.argv]), "environment": environment(),
              "scope": "actual pretrained 0.5B plus trained UVE adapter; one real training window; numerical correctness only",
              "precision": "production CUDA autocast bfloat16; FP32 latent state", "cfg_scale": 1.0,
              "compatibility_note": args.compatibility_note,
              "comparison": "sequential fixed-step cache vs sequential full-prefix recomputation; not upstream asynchronous sampler",
              "sample_id": sample["sample_id"], "route": sample["route"], "split": sample["split"],
              "latent_shape": list(shape), "seed": args.seed, "sampling_steps": args.sampling_steps,
              "adapter_training_step": state["step"], "base_sha256": base_hash,
              "checkpoint_sha256": sha256(checkpoint_path), "cache_index_sha256": index_hash,
              "sample_sha256": row["sha256"], "initial_latent_sha256": tensor_sha256(initial),
              "fixed_noise_sha256": tensor_sha256(noise), "condition_sha256": tensor_sha256(condition),
              "code_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in code_paths},
              "zero_init": {**zero_diff, "finite": zero_finite, "bitwise_identical": zero_identical},
              "cache_equivalence": {**diff, "max_abs_tolerance": args.max_abs_tolerance,
                                    "finite": finite, "observed_seeds_identical": seeds_identical,
                                    "caller_inputs_unchanged": inputs_unchanged},
              "model": model_info, "elapsed_seconds": time.perf_counter() - started,
              "runs": {label: {key: value for key, value in data.items() if key != "latents"} for label, data in results.items()},
              "timing_note": "verification timing only; no warmup, VAE, RGB metrics, or latency-comparison claim"}
    destination = args.output or args.run / "verification/actual-model-cache.json"
    write_json(destination, report)
    print(json.dumps({"report": str(destination), "status": report["status"],
                      "zero_init": report["zero_init"], "cache_equivalence": report["cache_equivalence"]}), flush=True)
    if not passed:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/miniworld-single-20261207")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sampling-steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1707)
    parser.add_argument("--max-abs-tolerance", type=float, default=0.1)
    parser.add_argument("--compatibility-note", help="Explicitly label a diagnostic using weights from an earlier implementation")
    args = parser.parse_args()
    if args.sampling_steps < 1 or not 0 < args.max_abs_tolerance <= 0.1:
        parser.error("steps must be positive; maximum absolute tolerance must be in (0, 0.1]")
    check(args)


if __name__ == "__main__":
    main()
