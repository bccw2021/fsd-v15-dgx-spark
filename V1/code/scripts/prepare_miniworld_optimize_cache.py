"""Resumable, partition-scoped frozen UVE/VAE cache for the optimization run.

Default access is train/dev only. Each window is processed and committed
individually; the two GPU models never need to coexist. Cache and intermediate
files bind the manifest, source NPZ, model weights and encoding implementation.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shlex
import sys
import time

import numpy as np
import torch

from miniworld_runtime import ROOT, VAE, PIN, SOURCE, environment, setup, sha256
from miniworld_motion_condition import causal_current_speed

PARTITIONS = frozenset(("train", "dev", "test"))
DEFAULT_PARTITIONS = frozenset(("train", "dev"))
IDENTITY_FIELDS = ("sample_id", "route", "split", "recording_day", "cutoff_timestamp_s")
OBSERVATIONS = ("history_timestamp_s", "history_speed_timestamp_s", "history_speed_mps")
SOURCE_FILES = ("scripts/prepare_miniworld_optimize_cache.py", "scripts/depthpro2_streaming_uve.py",
                "scripts/miniworld_runtime.py", "scripts/miniworld_motion_condition.py",
                "source/MiniWorld/miniworld/vae/codec.py", "source/MiniWorld/miniworld/vae/wan22_vae.py")


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False); handle.write("\n")
        handle.flush(); os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_torch_save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        torch.save(value, handle); handle.flush(); os.fsync(handle.fileno())
    os.replace(temporary, path)


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _partitions(values):
    result = set(values)
    if not result or not result <= PARTITIONS:
        raise ValueError("Choose a nonempty subset of train/dev/test")
    return result


def _inside(base, relative):
    path = (Path(base) / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(Path(base).resolve()):
        raise ValueError("Sample path must stay inside its declared directory")
    return path


def inventory(run, partitions=DEFAULT_PARTITIONS, need_cache=True):
    """Validate metadata globally; require cache coverage only for requested parts.

    No NPZ or sample cache is opened here, including sealed test samples.
    """
    run = Path(run); requested = _partitions(partitions)
    path = run / "data/manifest.json"; manifest = json.loads(path.read_text())
    if manifest.get("status") != "complete":
        raise ValueError("Data manifest must be complete before caching/training")
    rows = {}; day_parts = {}; route_parts = {}
    for row in manifest["samples"]:
        sid = row["sample_id"]; part = row["eval_partition"]
        if not isinstance(sid, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", sid) or sid in rows:
            raise ValueError("Unsafe or duplicate sample ID")
        if part not in PARTITIONS or row["split"] != ("train" if part == "train" else "val"):
            raise ValueError("Invalid partition/source split")
        if not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
            raise ValueError("Invalid source hash")
        _inside(run / "data", row["file"])
        for table, key in ((day_parts, row["recording_day"]), (route_parts, row["route"])):
            if key in table and table[key] != part:
                raise ValueError("Recording day or route crosses data partitions")
            table[key] = part
        rows[sid] = row
    if not rows or not requested <= {r["eval_partition"] for r in rows.values()}:
        raise ValueError("Requested partition is absent from the manifest")
    result = {"manifest_sha256": sha256(path), "manifest_path": str(path), "data_rows": rows,
              "partitions": sorted(requested), "windows": dict(Counter(r["eval_partition"] for r in rows.values())),
              "routes": dict(Counter(route_parts.values())), "recording_days": dict(Counter(day_parts.values()))}
    if need_cache:
        ip = run / "cache/index.json"; index = json.loads(ip.read_text())
        if index["manifest_sha256"] != result["manifest_sha256"]:
            raise ValueError("Cache refers to another manifest")
        if canonical_hash(index["identity"]) != index["identity_sha256"]:
            raise ValueError("Cache identity digest changed")
        cached = _validate_index_rows(index, result, run / "cache")
        selected = {sid for sid, row in rows.items() if row["eval_partition"] in requested}
        if not selected <= set(cached):
            raise ValueError("Requested cache partition is incomplete")
        result.update(cache_rows=cached, cache_index_sha256=sha256(ip), cache_identity_sha256=index["identity_sha256"],
                      uve_signature=index["uve_signature"], cache_index=index)
    return result


def _validate_index_rows(index, inv, directory):
    rows = {}
    for row in index["samples"]:
        sid = row["sample_id"]
        if sid in rows or sid not in inv["data_rows"]:
            raise ValueError("Duplicate or unknown cache sample")
        original = inv["data_rows"][sid]
        if any(row[k] != original[k] for k in IDENTITY_FIELDS) or row["partition"] != original["eval_partition"] or row["source_sha256"] != original["sha256"]:
            raise ValueError("Cache row identity disagrees with the manifest")
        _inside(directory, row["file"])
        rows[sid] = row
    return rows


def load_raw_sample(run, row):
    path = _inside(Path(run) / "data", row["file"])
    if sha256(path) != row["sha256"]:
        raise ValueError("Raw NPZ content hash changed: " + row["sample_id"])
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k].copy() for k in ("rgb", "history_rgb", "intrinsic", *OBSERVATIONS)}
        cutoff = float(data["cutoff_timestamp_s"])
    if cutoff != float(row["cutoff_timestamp_s"]):
        raise ValueError("Raw/manifest cutoff mismatch")
    if arrays["rgb"].shape != (9, 256, 448, 3) or arrays["history_rgb"].shape != (4, 256, 448, 3):
        raise ValueError("Expected nine RGB targets and four observed RGB frames")
    if arrays["rgb"].dtype != np.uint8 or arrays["history_rgb"].dtype != np.uint8 or not np.array_equal(arrays["history_rgb"][-1], arrays["rgb"][0]):
        raise ValueError("Invalid uint8 observed RGB seed")
    k = arrays["intrinsic"]
    if k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError("Invalid resized camera intrinsics")
    sample = {k: row[k] for k in IDENTITY_FIELDS}
    sample.update(partition=row["eval_partition"], eval_partition=row["eval_partition"], source_sha256=row["sha256"])
    sample.update({k: torch.from_numpy(v) for k, v in arrays.items()})
    for key in OBSERVATIONS:
        if tuple(sample[key].shape) != (4,):
            raise ValueError("Four observed time/speed values are required")
        if key in row and not np.array_equal(np.asarray(row[key]), arrays[key]):
            raise ValueError("Raw observation disagrees with manifest: " + key)
    causal_current_speed(sample)
    if torch.any(torch.diff(sample["history_timestamp_s"]) > .2 + 1e-7):
        raise ValueError("Observed history crosses the UVE reset gap")
    return sample


def _validate_payload(sample, row, inv, *, identity_hash, kind):
    if (sample.get("manifest_sha256") != inv["manifest_sha256"] or sample.get("cache_identity_sha256") != identity_hash
            or sample.get("cache_kind") != kind or sample.get("source_sha256") != row["sha256"]):
        raise ValueError("Cached payload signature/source mismatch")
    if any(sample.get(k) != row[k] for k in IDENTITY_FIELDS) or sample.get("partition") != row["eval_partition"] or sample.get("eval_partition") != row["eval_partition"]:
        raise ValueError("Cached payload identity mismatch")
    causal_current_speed(sample)
    if tuple(sample["uve_features"].shape) != (4, 384, 16, 28) or not torch.isfinite(sample["uve_features"]).all():
        raise ValueError("Invalid UVE features")
    depth = sample["depth_m"]
    if tuple(depth.shape) != (256, 448) or torch.isnan(depth).any() or torch.any(depth <= 0):
        raise ValueError("Invalid optical-axis depth; positive infinity alone is allowed")
    if kind == "complete":
        if tuple(sample["rgb"].shape) != (9, 256, 448, 3) or sample["rgb"].dtype != torch.uint8:
            raise ValueError("Invalid cached RGB")
        if tuple(sample["target_latents"].shape) != (1, 48, 3, 16, 28) or tuple(sample["initial_latent"].shape) != (1, 48, 1, 16, 28):
            raise ValueError("Invalid cached latent dimensions")
        if not torch.isfinite(sample["target_latents"]).all() or not torch.isfinite(sample["initial_latent"]).all():
            raise ValueError("Nonfinite cached latents")
        error = float((sample["target_latents"][:, :, :1] - sample["initial_latent"]).abs().max())
        if error > .02 or abs(error - sample["vae_seed_max_abs_error"]) > 1e-7:
            raise ValueError("VAE observed-seed causality contract failed")


def load_sample(run, inv, sample_id):
    """Load one verified CPU sample for caller-managed LRU training caches."""
    run = Path(run); row = inv["data_rows"][sample_id]
    if row["eval_partition"] not in inv["partitions"]:
        raise ValueError("Sample is outside this inventory's explicit access partitions")
    cached = inv["cache_rows"][sample_id]; path = _inside(run / "cache", cached["file"])
    if sha256(path) != cached["sha256"]:
        raise ValueError("Cached sample content hash changed")
    value = torch.load(path, map_location="cpu", weights_only=True)
    _validate_payload(value, row, inv, identity_hash=inv["cache_identity_sha256"], kind="complete")
    raw = load_raw_sample(run, row)
    for key in ("rgb", "intrinsic", *OBSERVATIONS):
        if not torch.equal(value[key], raw[key]):
            raise ValueError("Cache disagrees with source observation: " + key)
    return value


def iter_samples(run, inv, partitions=None):
    requested = _partitions(inv["partitions"] if partitions is None else partitions)
    if not requested <= set(inv["partitions"]):
        raise ValueError("Loader cannot expand inventory access partitions")
    for sid, row in sorted(inv["data_rows"].items()):
        if row["eval_partition"] in requested:
            yield load_sample(run, inv, sid)


def load_samples(run, inv, partitions=None):
    return list(iter_samples(run, inv, partitions))


def encoder_identity(inv):
    dp = ROOT / "Depth Pro 2/models/DepthPro2-S"
    dp_source = ROOT / "Depth Pro 2/code/src/depth_pro_2"
    return {"schema": "miniworld-optimize-frozen-cache-v1", "manifest_sha256": inv["manifest_sha256"],
            "code_sha256": {name: sha256(ROOT / name) for name in SOURCE_FILES},
            "depthpro2_upstream_sha256": {name: sha256(dp_source / name) for name in
                ("model.py", "streaming.py", "network/encoder.py", "network/decoder.py")},
            "depthpro2_weights_sha256": sha256(dp / "model.safetensors"), "depthpro2_config_sha256": sha256(dp / "config.json"),
            "vae_sha256": sha256(VAE), "uve": {"window": 4, "max_gap_s": .2, "reset_every_window": True,
                "dtype": "float32", "tf32": False}, "vae": {"dtype": "float32", "autocast": False,
                "seed_encoded_separately": True, "seed_max_abs_tolerance": .02},
            "dimensions": {"rgb": [9, 256, 448, 3], "history": 4, "latent": [1, 48, 3, 16, 28]},
            "runtime": {"torch": str(torch.__version__), "numpy": np.__version__, "python": platform.python_version(), "cuda": torch.version.cuda}}


def verify_reuse_signature(old_index, identity):
    """Require the historical frozen feature/codec identities, not just shapes."""
    signature = old_index["uve_signature"]
    expected = {"contract": "depthpro2-s-unbuffered-fp32-native-patch16-v1", "frozen": True,
                "window": 4, "max_gap_s": .2, "compute_precision": "fp32; autocast and TF32 disabled",
                "weights_sha256": identity["depthpro2_weights_sha256"],
                "config_sha256": identity["depthpro2_config_sha256"],
                "implementation_sha256": identity["code_sha256"]["scripts/depthpro2_streaming_uve.py"],
                "upstream_sha256": identity["depthpro2_upstream_sha256"]}
    if any(signature.get(key) != value for key, value in expected.items()):
        raise ValueError("Historical UVE signature does not match the current frozen encoder")
    old_env = old_index["environment"]
    if (old_index["vae_sha256"] != identity["vae_sha256"] or old_env["miniworld_revision"] != PIN
            or old_env["versions"]["torch"] != identity["runtime"]["torch"]
            or old_env["versions"]["numpy"] != identity["runtime"]["numpy"]
            or old_env["python"] != identity["runtime"]["python"] or old_env["cuda"] != identity["runtime"]["cuda"]):
        raise ValueError("Historical VAE weight/runtime/revision does not match")


def reuse_context(old_run, identity):
    """Read the explicitly selected old run's audited cache, without image metrics."""
    import subprocess
    old_run = Path(old_run); ip = old_run / "cache/index.json"
    index = json.loads(ip.read_text()); verify_reuse_signature(index, identity)
    mp = old_run / "data-complete/manifest.json"
    if not mp.exists(): mp = old_run / "data/manifest.json"
    manifest = json.loads(mp.read_text())
    if manifest["status"] != "complete" or sha256(mp) != index["manifest_sha256"]:
        raise ValueError("Historical manifest/cache mismatch")
    audit_path = old_run / "cache-audit.json"; audit = json.loads(audit_path.read_text())
    if audit["status"] != "passed" or audit["cache_index_sha256"] != sha256(ip) or audit["manifest_sha256"] != sha256(mp):
        raise ValueError("Historical cache lacks its matching successful audit")
    # The old index did not embed codec source hashes. Its frozen dev selection
    # binds codec.py; the VAE implementation must remain the pristine pinned file.
    selection_path = old_run / "selection.json"; selection = json.loads(selection_path.read_text())
    codec = "source/MiniWorld/miniworld/vae/codec.py"
    if selection["source_sha256"][codec] != identity["code_sha256"][codec]:
        raise ValueError("Historical codec wrapper changed")
    vae_source = subprocess.check_output(["git", "-C", str(SOURCE), "show", PIN + ":miniworld/vae/wan22_vae.py"])
    if hashlib.sha256(vae_source).hexdigest() != identity["code_sha256"]["source/MiniWorld/miniworld/vae/wan22_vae.py"]:
        raise ValueError("VAE implementation differs from the pinned historical revision")
    return {"directory": old_run / "cache", "rows": {r["sample_id"]: r for r in index["samples"]},
            "data_rows": {r["sample_id"]: r for r in manifest["samples"]}, "uve_signature": index["uve_signature"],
            "index_sha256": sha256(ip), "audit_sha256": sha256(audit_path), "selection_sha256": sha256(selection_path)}


def reuse_sample(run, inv, identity_hash, row, old):
    """Repackage only byte-identical historical train windows; restore real CAN."""
    sid = row["sample_id"]; previous = old["data_rows"].get(sid); entry = old["rows"].get(sid)
    if row["eval_partition"] != "train" or previous is None or entry is None:
        return None
    if previous["eval_partition"] != "train" or entry["partition"] != "train":
        return None
    if previous["sha256"] != row["sha256"]:
        return None  # Same identifier alone never authorizes tensor reuse.
    if any(previous[key] != row[key] for key in IDENTITY_FIELDS):
        raise ValueError("Byte-identical reuse sample has conflicting identity")
    path = _inside(old["directory"], entry["file"])
    if sha256(path) != entry["sha256"]:
        raise ValueError("Historical cache file hash mismatch")
    previous_sample = torch.load(path, map_location="cpu", weights_only=True)
    if previous_sample["source_sha256"] != row["sha256"] or any(previous_sample[key] != row[key] for key in IDENTITY_FIELDS):
        raise ValueError("Historical cached payload identity mismatch")
    if previous_sample.get("partition", previous_sample.get("eval_partition")) != "train":
        raise ValueError("Historical cached payload is not training data")
    raw = load_raw_sample(run, row)
    for key in ("rgb", "intrinsic", "history_timestamp_s"):
        if not torch.equal(previous_sample[key], raw[key]):
            raise ValueError("Historical tensor disagrees with the byte-identical raw window")
    value = {key: raw[key] for key in (*IDENTITY_FIELDS, "partition", "eval_partition", "source_sha256", "rgb", "intrinsic", *OBSERVATIONS)}
    value.update({key: previous_sample[key] for key in ("uve_features", "depth_m", "target_latents", "initial_latent")})
    value.update(cache_kind="complete", manifest_sha256=inv["manifest_sha256"], cache_identity_sha256=identity_hash,
                 vae_seed_max_abs_error=float((value["target_latents"][:, :, :1] - value["initial_latent"]).abs().max()),
                 reuse={"file": str(path), "sha256": entry["sha256"], "index_sha256": old["index_sha256"],
                        "audit_sha256": old["audit_sha256"], "selection_sha256": old["selection_sha256"],
                        "policy": "identical train NPZ bytes and frozen UVE/VAE identities; real CAN restored from raw source"})
    _validate_payload(value, row, inv, identity_hash=identity_hash, kind="complete")
    return value


def open_index(path, inv, identity, kind, run_environment=None):
    path = Path(path); expected = canonical_hash(identity)
    if path.exists():
        value = json.loads(path.read_text())
        if value.get("identity") != identity or value.get("identity_sha256") != expected or value.get("manifest_sha256") != inv["manifest_sha256"] or value.get("kind") != kind:
            raise ValueError("Refusing resume after manifest/model/code/encoding-signature change")
        _validate_index_rows(value, inv, path.parent)
        return value
    value = {"schema": "miniworld-optimize-cache-index-v1", "kind": kind, "manifest_sha256": inv["manifest_sha256"],
             "identity": identity, "identity_sha256": expected, "uve_signature": None, "environment": run_environment,
             "vae_sha256": identity.get("vae_sha256"), "samples": [], "complete_partitions": [],
             "created_utc": datetime.now(timezone.utc).isoformat(), "command": shlex.join([sys.executable, *sys.argv])}
    atomic_json(path, value)
    return value


def commit_sample(path, value, index_path, index, inv):
    """Commit data before its index entry; resume can adopt a verified orphan."""
    path = Path(path); row = inv["data_rows"][value["sample_id"]]
    _validate_payload(value, row, inv, identity_hash=index["identity_sha256"], kind=index["kind"])
    atomic_torch_save(path, value)
    entry = {k: row[k] for k in IDENTITY_FIELDS}
    entry.update(partition=row["eval_partition"], source_sha256=row["sha256"], file=path.name, sha256=sha256(path))
    existing = {r["sample_id"]: r for r in index["samples"]}; existing[row["sample_id"]] = entry
    index["samples"] = [existing[sid] for sid in sorted(existing)]
    index["complete_partitions"] = sorted(part for part in PARTITIONS if
        any(r["eval_partition"] == part for r in inv["data_rows"].values()) and
        all(sid in existing for sid, r in inv["data_rows"].items() if r["eval_partition"] == part))
    index["updated_utc"] = datetime.now(timezone.utc).isoformat()
    atomic_json(index_path, index)


def recover_or_validate(path, index_path, index, inv, row):
    """Verify indexed data or adopt a fully-written file left before index commit."""
    path = Path(path); entries = {r["sample_id"]: r for r in index["samples"]}; entry = entries.get(row["sample_id"])
    if entry is not None and (not path.exists() or sha256(path) != entry["sha256"]):
        raise ValueError("Indexed cache file is missing or changed")
    if not path.exists(): return None
    sample = torch.load(path, map_location="cpu", weights_only=True)
    _validate_payload(sample, row, inv, identity_hash=index["identity_sha256"], kind=index["kind"])
    # Check original bytes even when computation can be skipped.
    if sha256(_inside(Path(inv["manifest_path"]).parent, row["file"])) != row["sha256"]:
        raise ValueError("Source NPZ changed during resume")
    if entry is None:
        commit_sample(path, sample, index_path, index, inv)
    return sample


def _sync(device):
    if torch.device(device).type == "cuda": torch.cuda.synchronize(device)


def encode_uve(raw, uve, inv, identity_hash, device="cuda"):
    uve.reset(raw["sample_id"]); features = []; timings = []; resets = []
    for frame, stamp in zip(raw["history_rgb"], raw["history_timestamp_s"]):
        _sync(device); started = time.perf_counter()
        pred = uve.step(frame, float(stamp), raw["sample_id"], float(raw["intrinsic"][0, 0]))
        _sync(device); timings.append(time.perf_counter() - started)
        resets.append(pred["reset_reason"]); features.append(pred["features"].detach().cpu().float())
    if resets != ["manual_reset", None, None, None]:
        raise ValueError("A history window was not encoded as one explicitly reset causal stream")
    sample = {k: raw[k] for k in (*IDENTITY_FIELDS, "partition", "eval_partition", "source_sha256", "intrinsic", *OBSERVATIONS)}
    sample.update(uve_features=torch.stack(features), depth_m=pred["depth_m"].detach().cpu().float(),
                  uve_frame_seconds=timings, uve_reset_reasons=resets, manifest_sha256=inv["manifest_sha256"],
                  cache_identity_sha256=identity_hash, cache_kind="uve")
    return sample


def encode_vae(staged, raw, vae, device="cuda"):
    from miniworld.vae.codec import vae_encode
    if vae.dtype != torch.float32:
        raise ValueError("Cache labels must retain the original FP32 VAE encoding")
    video = raw["rgb"].to(device).permute(3, 0, 1, 2)[None].float() / 127.5 - 1.
    _sync(device); started = time.perf_counter()
    with torch.no_grad(), torch.autocast(torch.device(device).type, enabled=False):
        target = vae_encode(vae, video); seed = vae_encode(vae, video[:, :, :1])
    _sync(device)
    error = float((target[:, :, :1] - seed).abs().max())
    if not np.isfinite(error) or error > .02:
        raise ValueError("VAE seed causality tolerance exceeded")
    return {**staged, "cache_kind": "complete", "rgb": raw["rgb"],
            "target_latents": target.detach().cpu().float(), "initial_latent": seed.detach().cpu().float(),
            "vae_seed_max_abs_error": error, "vae_encode_seconds": time.perf_counter() - started}


def progress(run, stage, completed, total, partitions):
    value = {"stage": stage, "completed": completed, "total": total, "partitions": sorted(partitions),
             "updated_utc": datetime.now(timezone.utc).isoformat()}
    atomic_json(Path(run) / "cache/progress.json", value); print(json.dumps(value), flush=True)


def prepare(args):
    from depthpro2_streaming_uve import StreamingDepthPro2UVE
    from miniworld.vae.codec import load_wan22_vae
    inv = inventory(args.run, args.partitions, need_cache=False); identity = encoder_identity(inv)
    rows = [row for _, row in sorted(inv["data_rows"].items()) if row["eval_partition"] in args.partitions]
    final_dir, stage_dir = args.run / "cache", args.run / "cache/uve-stage"
    final_path, stage_path = final_dir / "index.json", stage_dir / "index.json"
    env = environment()
    final = open_index(final_path, inv, identity, "complete", env)
    staged = open_index(stage_path, inv, identity, "uve", env)
    if final["uve_signature"] is not None and staged["uve_signature"] is not None and final["uve_signature"] != staged["uve_signature"]:
        raise ValueError("UVE signature disagrees between stages")
    old = reuse_context(args.reuse_run, identity) if args.reuse_run is not None else None
    # Recover/verify one file at a time; no 1,056-sample tensor list is retained.
    pending = []
    for row in rows:
        if recover_or_validate(final_dir / (row["sample_id"] + ".pt"), final_path, final, inv, row) is None:
            reused = reuse_sample(args.run, inv, final["identity_sha256"], row, old) if old is not None else None
            if reused is None:
                pending.append(row)
            else:
                for index, ip in ((final, final_path), (staged, stage_path)):
                    if index["uve_signature"] is not None and index["uve_signature"] != old["uve_signature"]:
                        raise ValueError("Historical and current UVE signatures disagree")
                    index["uve_signature"] = old["uve_signature"]; atomic_json(ip, index)
                commit_sample(final_dir / (row["sample_id"] + ".pt"), reused, final_path, final, inv)
                del reused
                progress(args.run, "cache_reused", len(final["samples"]), len(rows), args.partitions)
    uve = None
    for number, row in enumerate(pending):
        path = stage_dir / (row["sample_id"] + ".pt")
        if recover_or_validate(path, stage_path, staged, inv, row) is None:
            if uve is None:
                uve = StreamingDepthPro2UVE(window=4, max_gap_s=.2)
                signature = uve.signature()
                for index, ip in ((final, final_path), (staged, stage_path)):
                    if index["uve_signature"] is not None and index["uve_signature"] != signature:
                        raise ValueError("UVE signature changed on resume")
                    index["uve_signature"] = signature; atomic_json(ip, index)
            raw = load_raw_sample(args.run, row)
            sample = encode_uve(raw, uve, inv, final["identity_sha256"])
            commit_sample(path, sample, stage_path, staged, inv)
            del raw, sample
        progress(args.run, "cache_uve", number + 1, len(pending), args.partitions)
    del uve; gc.collect(); torch.cuda.empty_cache()
    vae = None
    for number, row in enumerate(pending):
        if vae is None: vae = load_wan22_vae({"vae_checkpoint": str(VAE)})
        stage = recover_or_validate(stage_dir / (row["sample_id"] + ".pt"), stage_path, staged, inv, row)
        if stage is None: raise ValueError("Missing intermediate UVE cache")
        raw = load_raw_sample(args.run, row)
        value = encode_vae(stage, raw, vae)
        commit_sample(final_dir / (row["sample_id"] + ".pt"), value, final_path, final, inv)
        del stage, raw, value
        progress(args.run, "cache_vae", number + 1, len(pending), args.partitions)
    del vae; gc.collect(); torch.cuda.empty_cache()
    inventory(args.run, args.partitions)
    progress(args.run, "cache_complete", len(rows), len(rows), args.partitions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/miniworld-optimize-20261207")
    parser.add_argument("--partitions", nargs="+", choices=sorted(PARTITIONS), default=["train", "dev"])
    parser.add_argument("--reuse-run", type=Path, help="Explicit prior audited run; reuse identical train windows only")
    args = parser.parse_args(); args.partitions = _partitions(args.partitions)
    setup(); prepare(args)


if __name__ == "__main__": main()
