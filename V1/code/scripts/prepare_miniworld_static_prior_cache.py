"""Independent, resumable observed-only static-prior sidecar for 1024 train windows.

Preflight and reader APIs are CPU-only. Build encodes one current RGB frame
repeated nine times with the frozen FP32 VAE. The existing optimize cache/index
is never modified; completed sidecar indices are immutable on resume.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import platform
import shlex
import sys
import time
import numpy as np
import torch
from miniworld_runtime import ROOT, VAE, sha256, setup
from miniworld_causal_warm_start import encode_observed_static_prior
from prepare_miniworld_optimize_cache import (inventory, load_sample,
    atomic_json, atomic_torch_save, canonical_hash)

EXPECTED_TRAIN_WINDOWS = 1024
SHAPE = (1, 48, 3, 16, 28)
SOURCES = ("scripts/prepare_miniworld_static_prior_cache.py",
    "scripts/miniworld_causal_warm_start.py", "scripts/prepare_miniworld_optimize_cache.py",
    "scripts/miniworld_runtime.py", "source/MiniWorld/miniworld/vae/codec.py",
    "source/MiniWorld/miniworld/vae/wan22_vae.py")
ROW_BINDINGS = ("sample_id", "partition", "route", "recording_day", "identity_sha256",
    "source_npz_sha256", "source_cache_sha256", "observed_rgb_sha256", "observed_seed_sha256",
    "prior_tensor_sha256", "seed_max_abs_error", "encode_seconds", "completed_utc")


def tensor_sha(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def inside(directory, relative):
    directory = Path(directory).resolve(); relative = Path(relative)
    path = (directory / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(directory):
        raise ValueError("Sidecar path must remain inside its directory")
    return path


def training_ids(inv, sample_ids=None):
    expected = sorted(sid for sid, row in inv["data_rows"].items() if row["eval_partition"] == "train")
    if len(expected) != EXPECTED_TRAIN_WINDOWS:
        raise ValueError("Expected exactly 1024 original optimize training windows")
    if sample_ids is not None:
        given = list(sample_ids)
        if len(given) != len(set(given)) or sorted(given) != expected:
            raise ValueError("Training requests must contain every train ID once, with no held-out IDs")
    return expected


def plan_inventory(data_run):
    """Read metadata and weight/source identities, never any sample RGB or tensor."""
    data_run = Path(data_run).resolve(); inv = inventory(data_run, partitions={"train"})
    manifest = json.loads(Path(inv["manifest_path"]).read_text())
    if manifest.get("schema") != "miniworld-optimize-single-camera-v1":
        raise ValueError("Expected the frozen optimization dataset")
    ids = training_ids(inv)
    vae_hash = sha256(VAE)
    if inv["cache_index"]["identity"]["vae_sha256"] != vae_hash:
        raise ValueError("Frozen VAE differs from independently encoded cached seed")
    identity = {"schema": "miniworld-static-prior-identity-v1",
        "manifest_sha256": inv["manifest_sha256"], "cache_index_sha256": inv["cache_index_sha256"],
        "vae_sha256": vae_hash, "code_sha256": {name: sha256(ROOT / name) for name in SOURCES},
        "training_sample_ids_sha256": canonical_hash(ids), "training_windows": len(ids),
        "prior_shape": list(SHAPE), "dtype": "torch.float32", "raw_frames": 9,
        "input": "Only current cached rgb[0], source-verified equal to current observation; repeated nine times",
        "seed": "Original independent single-frame cached seed retained; prior first latent max error<=0.02",
        "normalization": "uint8 RGB /127.5-1; original FP32 Wan latent scale unchanged",
        "encoder_precision": "Frozen FP32 weights, eval, outer autocast disabled; no parameter casting",
        "runtime": {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__}}
    plan = {"schema": "miniworld-static-prior-cache-plan-v1", "data_run": str(data_run),
        "partitions": ["train"], "sample_ids": ids, "identity": identity, "identity_sha256": canonical_hash(identity),
        "max_new_encodes": len(ids), "raw_tensor_bytes": len(ids) * int(np.prod(SHAPE)) * 4,
        "training_recording_days": sorted({inv["data_rows"][sid]["recording_day"] for sid in ids}),
        "training_routes": len({inv["data_rows"][sid]["route"] for sid in ids}),
        "test_image_access": False, "original_cache_index_modified": False}
    return plan, inv


def load_observed(data_run, inv, sid):
    """Return only current RGB and independent seed; never a future video prior."""
    if sid not in inv["data_rows"] or inv["data_rows"][sid]["eval_partition"] != "train":
        raise ValueError("Static-prior builder may load only training samples")
    sample = load_sample(data_run, inv, sid)
    frame = sample["rgb"][0].detach().clone(); seed = sample["initial_latent"].detach().clone()
    if frame.dtype != torch.uint8 or tuple(frame.shape) != (256, 448, 3):
        raise ValueError("Expected one current uint8 RGB frame")
    if seed.dtype != torch.float32 or tuple(seed.shape) != (1, 48, 1, 16, 28) or not torch.isfinite(seed).all():
        raise ValueError("Expected independently encoded finite FP32 seed")
    return frame, seed


def validate_prior(prior, seed):
    if (not isinstance(prior, torch.Tensor) or prior.dtype != torch.float32
            or tuple(prior.shape) != SHAPE or not torch.isfinite(prior).all()):
        raise ValueError("Static prior must be complete finite FP32 three-slot latents")
    if seed.dtype != torch.float32 or tuple(seed.shape) != (1,48,1,16,28) or not torch.isfinite(seed).all():
        raise ValueError("Independent seed must be finite FP32")
    error = float((prior[:, :, :1].detach().cpu()-seed.detach().cpu()).abs().max())
    if not np.isfinite(error) or error > .02:
        raise ValueError("Static-prior seed differs from independent observed seed by more than 0.02")
    return error


def check_row_source(row, inv, identity_hash):
    sid = row["sample_id"]
    if sid not in inv["data_rows"] or sid not in inv["cache_rows"]:
        raise ValueError("Unknown sidecar sample ID")
    source, cached = inv["data_rows"][sid], inv["cache_rows"][sid]
    if (row["partition"] != source["eval_partition"] or row["partition"] not in ("train", "dev")
            or row["route"] != source["route"] or row["recording_day"] != source["recording_day"]
            or row["identity_sha256"] != identity_hash or row["source_npz_sha256"] != source["sha256"]
            or row["source_cache_sha256"] != cached["sha256"]):
        raise ValueError("Sidecar source/partition/identity binding differs")
    if (not np.isfinite(row["encode_seconds"]) or row["encode_seconds"] < 0
            or not np.isfinite(row["seed_max_abs_error"]) or not 0 <= row["seed_max_abs_error"] <= .02):
        raise ValueError("Invalid sidecar timing or seed error")


def read_payload(out, row, identity_hash):
    path = inside(out, row["file"])
    if sha256(path) != row["sha256"]:
        raise ValueError("Sidecar file bytes changed")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("schema") != "miniworld-static-prior-sample-v1" or payload.get("identity_sha256") != identity_hash:
        raise ValueError("Sidecar payload schema/identity differs")
    if any(payload.get(key) != row[key] for key in ROW_BINDINGS):
        raise ValueError("Sidecar payload differs from index provenance")
    prior = payload["static_prior"]
    if (prior.dtype != torch.float32 or tuple(prior.shape) != SHAPE or not torch.isfinite(prior).all()
            or tensor_sha(prior) != row["prior_tensor_sha256"]):
        raise ValueError("Sidecar latent shape/precision/content differs")
    return prior


def _read_index(out, inv, expected_identity=None, require_complete=False):
    out = Path(out).resolve(); path = out / "index.json"
    value = json.loads(path.read_text()); identity = value["identity"]
    if value.get("schema") != "miniworld-static-prior-index-v1" or canonical_hash(identity) != value["identity_sha256"]:
        raise ValueError("Sidecar index identity digest differs")
    if expected_identity is not None and identity != expected_identity:
        raise ValueError("Sidecar encoding configuration/source changed on resume")
    if identity.get("schema") != "miniworld-static-prior-identity-v1" or value.get("status") not in ("in_progress", "complete"):
        raise ValueError("Unknown sidecar encoding contract or completion status")
    if identity["manifest_sha256"] != inv["manifest_sha256"] or identity["cache_index_sha256"] != inv["cache_index_sha256"]:
        raise ValueError("Sidecar refers to another original manifest/cache")
    if identity["vae_sha256"] != inv["cache_index"]["identity"]["vae_sha256"]:
        raise ValueError("Sidecar VAE differs from the source cache")
    if set(identity["code_sha256"]) != set(SOURCES) or any(sha256(ROOT/name) != checksum for name,checksum in identity["code_sha256"].items()):
        raise ValueError("Sidecar frozen encoding/reader source changed")
    if sha256(out / "plan.json") != value["plan_sha256"]:
        raise ValueError("Sidecar original plan changed")
    plan = json.loads((out / "plan.json").read_text())
    if plan["identity"] != identity or plan["identity_sha256"] != value["identity_sha256"]:
        raise ValueError("Sidecar plan and index differ")
    if require_complete and value.get("status") != "complete":
        raise ValueError("Training requires a complete, frozen static-prior cache")
    ids = training_ids(inv)
    if identity["training_sample_ids_sha256"] != canonical_hash(ids) or identity["training_windows"] != len(ids):
        raise ValueError("Sidecar training cohort differs")
    rows = {}
    for row in value["samples"]:
        sid = row["sample_id"]
        if sid in rows: raise ValueError("Duplicate sidecar sample")
        check_row_source(row, inv, value["identity_sha256"]); inside(out, row["file"])
        rows[sid] = row
    if require_complete and not set(ids) <= set(rows):
        raise ValueError("Complete sidecar is missing training samples")
    return value, rows


def static_prior_inventory(out, inv, sample_ids):
    """CPU metadata reader; returns only the exact 1024 train rows, even with dev in index."""
    ids = training_ids(inv, sample_ids); out = Path(out).resolve()
    index, all_rows = _read_index(out, inv, require_complete=True)
    selected = {}
    for sid in ids:
        row = all_rows[sid]
        if row["partition"] != "train": raise ValueError("Nontraining prior requested by training")
        path = inside(out, row["file"])
        if sha256(path) != row["sha256"]: raise ValueError("Training sidecar file hash changed")
        selected[sid] = dict(row)
    return {"directory": str(out), "identity_sha256": index["identity_sha256"],
        "index_sha256": sha256(out / "index.json"), "identity": index["identity"], "samples": selected}


def load_static_prior(out, prior_inv, sid):
    """Return a verified CPU FP32 tensor; request must be from the train-only inventory."""
    out = Path(out).resolve()
    if str(out) != prior_inv["directory"] or sid not in prior_inv["samples"]:
        raise ValueError("Prior outside declared training inventory")
    row = prior_inv["samples"][sid]
    if row["partition"] != "train": raise ValueError("Training may not load a held-out prior")
    if sha256(out / "index.json") != prior_inv["index_sha256"]:
        raise ValueError("Frozen static-prior index changed after training inventory creation")
    return read_payload(out, row, prior_inv["identity_sha256"])


def _index_value(plan, plan_hash, rows, complete):
    return {"schema": "miniworld-static-prior-index-v1", "status": "complete" if complete else "in_progress",
        "identity": plan["identity"], "identity_sha256": plan["identity_sha256"], "plan_sha256": plan_hash,
        "samples": [rows[sid] for sid in sorted(rows)], "windows": dict(Counter(row["partition"] for row in rows.values())),
        "expected_training_windows": len(plan["sample_ids"]), "test_images_read": False}


def build_cache(out, data_run, plan, inv, *, encoder, observation_loader=load_observed, limit=None):
    """Per-window commits and orphan recovery; injectable CPU encoder for contract tests."""
    out = Path(out).resolve()
    # Never let a sidecar replace or live inside the original source cache.
    original_cache = (Path(data_run).resolve() / "cache")
    if out == original_cache or out.is_relative_to(original_cache):
        raise ValueError("Static-prior sidecar must be separate from the original cache")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".build.lock").open("a") as lock:
        try: fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error: raise RuntimeError("Another process is building this sidecar") from error
        plan_path, index_path = out / "plan.json", out / "index.json"
        if plan_path.exists():
            if json.loads(plan_path.read_text()) != plan:
                raise ValueError("Immutable sidecar plan changed; use a new directory")
        else:
            if index_path.exists(): raise ValueError("Index exists without its original plan")
            atomic_json(plan_path, plan)
        rows = {}
        if index_path.exists():
            old, rows = _read_index(out, inv, plan["identity"])
            if not set(rows) <= set(plan["sample_ids"]):
                raise ValueError("Train-only builder may not append to an index containing other samples")
            for row in rows.values(): read_payload(out, row, plan["identity_sha256"])
            if old["status"] == "complete":
                training_ids(inv, rows.keys())
                return {"status": "complete", "new_encodes": 0, "recovered": 0, "completed": len(rows), "index_sha256": sha256(index_path)}
        else: atomic_json(index_path, _index_value(plan, sha256(plan_path), rows, False))
        sample_dir = out / "samples"; sample_dir.mkdir(exist_ok=True)
        allowed = {sid + ".pt" for sid in plan["sample_ids"]}
        if any(p.name not in allowed for p in sample_dir.glob("*.pt")):
            raise ValueError("Unknown/orphan held-out sample file in train-only sidecar")
        encoded = recovered = 0
        for sid in plan["sample_ids"]:
            if sid in rows: continue
            if limit is not None and encoded >= limit: break
            frame, seed = observation_loader(data_run, inv, sid)
            source, cached = inv["data_rows"][sid], inv["cache_rows"][sid]
            path = sample_dir / (sid + ".pt")
            if path.exists():
                payload = torch.load(path, map_location="cpu", weights_only=True)
                row = {key: payload[key] for key in ROW_BINDINGS}
                row.update(file=str(path.relative_to(out)), sha256=sha256(path))
                check_row_source(row, inv, plan["identity_sha256"])
                prior = read_payload(out, row, plan["identity_sha256"])
                error = validate_prior(prior, seed)
                if (tensor_sha(frame) != row["observed_rgb_sha256"] or tensor_sha(seed) != row["observed_seed_sha256"]
                        or abs(error-row["seed_max_abs_error"]) > 1e-7):
                    raise ValueError("Recovered orphan differs from original observation/seed")
                recovered += 1
            else:
                prior, seconds = encoder(frame)
                error = validate_prior(prior, seed); prior = prior.detach().cpu().contiguous()
                if not np.isfinite(seconds) or seconds < 0: raise ValueError("Invalid measured prior-encode time")
                payload = {"schema": "miniworld-static-prior-sample-v1", "sample_id": sid, "partition": "train",
                    "route": source["route"], "recording_day": source["recording_day"], "identity_sha256": plan["identity_sha256"],
                    "source_npz_sha256": source["sha256"], "source_cache_sha256": cached["sha256"],
                    "observed_rgb_sha256": tensor_sha(frame), "observed_seed_sha256": tensor_sha(seed),
                    "prior_tensor_sha256": tensor_sha(prior), "seed_max_abs_error": error, "encode_seconds": float(seconds),
                    "completed_utc": datetime.now(timezone.utc).isoformat(), "static_prior": prior}
                atomic_torch_save(path, payload)
                row = {key: payload[key] for key in ROW_BINDINGS}
                row.update(file=str(path.relative_to(out)), sha256=sha256(path)); encoded += 1
            rows[sid] = row; complete = len(rows) == len(plan["sample_ids"])
            atomic_json(index_path, _index_value(plan, sha256(plan_path), rows, complete))
            progress = {"stage": "complete" if complete else "encoding", "completed": len(rows), "total": len(plan["sample_ids"]),
                "new_encodes_this_process": encoded, "recovered_this_process": recovered,
                "last": {key: row[key] for key in ("sample_id", "encode_seconds", "seed_max_abs_error", "sha256")}}
            atomic_json(out / "progress.json", progress); print(json.dumps(progress), flush=True)
        complete = len(rows) == len(plan["sample_ids"])
        return {"status": "complete" if complete else "partial", "new_encodes": encoded, "recovered": recovered,
                "completed": len(rows), "index_sha256": sha256(index_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "build")); parser.add_argument("--data-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True); parser.add_argument("--limit", type=int,
        help="Optional bounded new-encode count; produces partial cache for safe continuation")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0: parser.error("--limit must be positive")
    plan, inv = plan_inventory(args.data_run)
    if args.action == "preflight":
        print(json.dumps({**plan, "out": str(args.out.resolve()), "sample_ids": "1024 exact train IDs bound by digest",
                          "GPU_operations": False, "sample_RGB_read": False}, indent=2)); return
    setup(); vae = None
    def encode(frame):
        nonlocal vae
        if vae is None:
            from miniworld.vae.codec import load_wan22_vae
            vae = load_wan22_vae({"vae_checkpoint": str(VAE)}); vae.dtype = torch.float32
            vae.model.eval().requires_grad_(False)
        torch.cuda.synchronize(); started = time.perf_counter()
        with torch.autocast("cuda", enabled=False):
            latent, _ = encode_observed_static_prior(vae, frame, latent_frames=3, device="cuda")
        torch.cuda.synchronize(); elapsed = time.perf_counter()-started
        return latent, elapsed
    result = build_cache(args.out, args.data_run, plan, inv, encoder=encode, limit=args.limit)
    print(json.dumps({**result, "command": shlex.join([sys.executable, *sys.argv])}), flush=True)


if __name__ == "__main__": main()
