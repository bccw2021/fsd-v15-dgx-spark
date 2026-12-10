"""Post-run CUDA reconstruction of logged warm-start Gaussian/condition inputs.

No model or VAE inference is performed. Every reconstructed tensor must match
the original run's recorded hash before it can be saved as supplementary proof.
These are post-hoc reconstructions, not tensors saved during the original run.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import sys
import numpy as np
import torch
from miniworld_runtime import ROOT, setup, sha256, environment
from prepare_miniworld_optimize_cache import inventory, load_sample
from evaluate_miniworld_lora_ablations import newdev_ids, observed_input, build_condition, noise_for, condition_hashes
from evaluate_miniworld_expanded import tensor_digest
from evaluate_miniworld_lora import atomic_npz
from train_miniworld_matched import atomic_json


def bindings(run):
    run = Path(run)
    paths = {key: run / name for key, name in (("plan", "plan.json"),
        ("results", "results.json"), ("rows", "rows.jsonl"), ("parity", "parity.json"),
        ("prior_encodings", "prior-encodings.json"))}
    if any(not path.is_file() for path in paths.values()):
        raise ValueError("A completed warm-start evaluation is required before reconstruction")
    plan, results = (json.loads(paths[key].read_text()) for key in ("plan", "results"))
    rows = [json.loads(line) for line in paths["rows"].read_text().splitlines() if line.strip()]
    if results["plan"] != plan or results["rows"] != rows or len(rows) != 256:
        raise ValueError("Completed plan/results/256 rows differ")
    if plan["schema"] != "miniworld-lora-causal-warm-start-dev-v1" or plan["start_noise_times"] != [.25, .5, .75, 1.]:
        raise ValueError("Wrong warm-start contract")
    for name, value in plan["code_sha256"].items():
        if sha256(ROOT / name) != value:
            raise ValueError("Frozen warm-start source changed: " + name)
    return plan, rows, {key: sha256(path) for key, path in paths.items()}


def validate_reconstruction(noise, condition, noise_seed, row):
    if tuple(noise.shape) != (1, 48, 3, 16, 28) or noise.dtype != torch.float32 or not torch.isfinite(noise).all():
        raise ValueError("Expected the original finite FP32 Gaussian shape")
    if tuple(condition.shape) != (1, 3, 1105, 16, 28) or condition.dtype != torch.float32 or not torch.isfinite(condition).all():
        raise ValueError("Expected the original finite FP32 condition shape")
    hashes = {"noise_sha256": tensor_digest(noise), **condition_hashes(condition)}
    if noise_seed != row["noise_seed"] or any(row[key] != value for key, value in hashes.items()):
        raise ValueError("Post-hoc CUDA reconstruction is not bit-identical to original logged input")
    return hashes


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True, help="Completed warm-start result directory")
    p.add_argument("--data-run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Use a new supplemental directory")
    if args.out.resolve().is_relative_to((args.run / "raw").resolve()):
        raise ValueError("Supplemental proof must not modify original raw directory")
    setup(); plan, rows, original = bindings(args.run)
    inv = inventory(args.data_run, partitions={"dev"})
    ids = newdev_ids(inv, json.loads(Path(inv["manifest_path"]).read_text()))
    if ids != [row["sample_id"] for row in plan["samples"]] or any(plan[key] != inv[key]
            for key in ("manifest_sha256", "cache_index_sha256")):
        raise ValueError("Supplemental reconstruction must use exactly the original new dev")
    lookup = {(row["sample_id"], row["mode"]): row for row in rows}
    args.out.mkdir(parents=True, exist_ok=True)
    output = {"schema": "miniworld-warm-input-reconstruction-v1", "status": "preparing",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": shlex.join([sys.executable, *sys.argv]), "original_run": str(args.run.resolve()),
        "original_sha256": original, "manifest_sha256": inv["manifest_sha256"], "cache_index_sha256": inv["cache_index_sha256"],
        "source_sha256": {**plan["code_sha256"], "scripts/export_miniworld_warm_inputs.py": sha256(__file__)},
        "environment": environment(), "samples": [], "model_or_VAE_inference": False,
        "evidence_scope": "Post-hoc same-device/dtype/seed reconstruction; exact agreement with original logged hashes is mandatory. Not direct storage during the original inference and not included in its timing."}
    atomic_json(args.out / "index.json", output)
    for sid in ids:
        sample = load_sample(args.data_run, inv, sid); source = observed_input(sample)
        noise, noise_seed = noise_for(source, device="cuda")
        condition, meta = build_condition(source, "correct", plan["scale"], device="cuda")
        for t0 in (.25, .5, .75):
            row = lookup[sid, f"t0_{t0}"]
            hashes = validate_reconstruction(noise, condition, noise_seed, row)
            if meta != row["condition_metadata"]:
                raise ValueError("Reconstructed condition metadata differs from original")
        path = args.out / "tensors" / f"{sid}.npz"
        atomic_npz(path, gaussian_noise=noise.cpu().numpy(), condition=condition.cpu().numpy())
        output["samples"].append({"sample_id": sid, "file": str(path.relative_to(args.out)),
            "sha256": sha256(path), "noise_seed": noise_seed, **hashes,
            "gaussian_dtype": "float32", "gaussian_shape": list(noise.shape), "generation_device": "cuda",
            "source_sha256": inv["data_rows"][sid]["sha256"], "cache_sha256": inv["cache_rows"][sid]["sha256"]})
        atomic_json(args.out / "index.json", output)
    if bindings(args.run)[2] != original:
        raise ValueError("Original warm-start artifacts changed during reconstruction")
    output["status"] = "complete"; atomic_json(args.out / "index.json", output)
    print(json.dumps({"status": "complete", "windows": len(output["samples"]),
        "index_sha256": sha256(args.out / "index.json"), "original_logged_input_hashes_exact": True}), flush=True)


if __name__ == "__main__":
    main()
