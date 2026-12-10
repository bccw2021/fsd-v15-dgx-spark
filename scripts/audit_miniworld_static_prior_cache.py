"""Read-only CPU check of every train prior and its observed RGB/seed source."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import time
import torch
from audit_miniworld_lora_common import Checks, digest, resolve
from prepare_miniworld_optimize_cache import inventory, atomic_json
from prepare_miniworld_static_prior_cache import (training_ids, static_prior_inventory,
    read_payload, load_observed, tensor_sha, validate_prior)


def audit(data_run, out):
    start = time.monotonic(); check = Checks(); data_run, out = resolve(data_run), resolve(out)
    torch.set_num_threads(2)
    inv = inventory(data_run, partitions={"train"}); ids = training_ids(inv)
    sidecar = static_prior_inventory(out, inv, ids); max_error = 0.; hashes = {}
    for number, sid in enumerate(ids, 1):
        row = sidecar["samples"][sid]
        prior = read_payload(out, row, sidecar["identity_sha256"])
        frame, seed = load_observed(data_run, inv, sid)
        check(row["observed_rgb_sha256"] == tensor_sha(frame), "Prior RGB is not the source current frame")
        check(row["observed_seed_sha256"] == tensor_sha(seed), "Prior seed differs from independent observed cache")
        error = validate_prior(prior, seed)
        check(error == row["seed_max_abs_error"], "Stored seed error differs")
        max_error = max(max_error, error); hashes[row["file"]] = row["sha256"]
        if number % 128 == 0: print({"verified_train_priors": number}, flush=True)
    check(digest(out / "index.json") == sidecar["index_sha256"], "Index changed during audit")
    report = {"schema": "miniworld-static-prior-cache-audit-v1", "status": "passed", "checks": check.count,
        "completed_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.monotonic() - start,
        "training_windows": len(ids), "training_days": len({row["recording_day"] for row in sidecar["samples"].values()}),
        "identity_sha256": sidecar["identity_sha256"], "index_sha256": sidecar["index_sha256"],
        "source_sha256": {"manifest": inv["manifest_sha256"], "cache_index": inv["cache_index_sha256"],
            "plan": digest(out / "plan.json"), "audit_code": digest(Path(__file__)),
            "cache_builder": digest(Path(__file__).parent / "prepare_miniworld_static_prior_cache.py")},
        "prior_file_sha256": hashes, "all_current_RGB_and_independent_seed_hashes_verified": True,
        "maximum_seed_absolute_error": max_error, "prior_shape": [1,48,3,16,28], "prior_dtype": "float32",
        "test_images_or_predictions_read": False, "gpu_used": False,
        "limitations": "All 1024 saved FP32 priors, original source/cache bytes and current-frame/seed bindings checked. VAE encoding was not rerun; prior causality additionally rests on the frozen single-frame encoder source and previously passed CPU contract tests."}
    atomic_json(out / "audit.json", report)
    print({k: report[k] for k in ("status", "checks", "training_windows", "elapsed_seconds", "maximum_seed_absolute_error")}, flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--data-run", required=True); p.add_argument("--out", required=True)
    args = p.parse_args(); audit(args.data_run, args.out)
