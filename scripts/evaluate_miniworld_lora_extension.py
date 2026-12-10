"""Evaluate later LoRA checkpoints, copying already-audited new-dev baselines.

The three baselines retain their original arrays, metrics and historical times.
Only requested new candidates are generated. Reused timing is explicitly not a
measurement of this execution, and no test release or final success is inferred.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import sys

import numpy as np
import torch

from miniworld_runtime import ROOT, BASE, VAE, setup, environment, sha256
from miniworld_lora import inject_attention_lora
from train_miniworld_lora import checkpoint_training_info, assert_days_disjoint
from train_miniworld_matched import atomic_json
from prepare_miniworld_optimize_cache import inventory, load_sample
from evaluate_miniworld_lora import (BASELINES, EVAL_SOURCES, atomic_npz, validate_candidate,
    validate_row_coverage, summarize)
from evaluate_miniworld_lora_ablations import newdev_ids, require_dev
from evaluate_miniworld_motion import MotionEngine, contact
from evaluate_miniworld_expanded import score_prediction
from diagnose_miniworld_quality import generate

SOURCES = tuple(dict.fromkeys((*EVAL_SOURCES, "scripts/evaluate_miniworld_lora_extension.py",
    "scripts/evaluate_miniworld_lora_ablations.py", "scripts/summarize_miniworld_expanded.py")))
AUDIT_SOURCES = {"audit_code": "scripts/audit_miniworld_lora_evaluation.py",
    "audit_common": "scripts/audit_miniworld_lora_common.py",
    "observation_guard": "scripts/audit_miniworld_matched_evaluation.py"}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--data-run", type=Path, required=True)
    p.add_argument("--data-kind", choices=("optimize",), default="optimize")
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--steps", type=int, choices=(2000, 4000), nargs="+", default=[2000, 4000])
    p.add_argument("--scales", type=float, choices=(.01, 0.), nargs="+", default=[.01, 0.])
    p.add_argument("--out", type=Path)
    return p


def validate_request(steps, scales):
    if not steps or sorted(set(steps)) != steps or not set(steps) <= {2000, 4000}:
        raise ValueError("Distinct increasing later checkpoints 2000/4000 are required")
    if len(scales) != 2 or set(scales) != {.01, 0.}:
        raise ValueError("Both fixed scales .01 and 0 must be evaluated once")


def safe_raw(directory, relative):
    if Path(relative).is_absolute():
        raise ValueError("Reference raw path must be relative")
    directory = Path(directory).resolve(); path = (directory / relative).resolve()
    if not path.is_relative_to(directory / "raw"):
        raise ValueError("Reference raw path must remain in its raw directory")
    return path


def validate_reference(directory, run, inv, sample_ids, incumbent_history):
    """Accept only a completed, unchanged, independently audited main evaluation."""
    directory, run = Path(directory).resolve(), Path(run).resolve()
    audit_path = directory / "audit.json"
    if not audit_path.is_file():
        raise ValueError("Reference requires a completed passing audit.json")
    audit = json.loads(audit_path.read_text())
    if audit.get("schema") != "miniworld-lora-development-audit-v1" or audit.get("status") != "passed":
        raise ValueError("Reference audit did not pass the main development audit contract")
    if audit.get("test_images_or_predictions_read") is not False:
        raise ValueError("Reference audit does not preserve sealed-test access restrictions")
    if audit.get("baselines_completed_before_LoRA_installation_schedule") is not True:
        raise ValueError("Reference lacks an audited uncontaminated baseline schedule")
    plan_path, results_path, rows_path = (directory / name for name in ("plan.json", "results.json", "rows.jsonl"))
    bindings = audit["source_sha256"]
    expected = {"plan": sha256(plan_path), "results": sha256(results_path), "rows": sha256(rows_path),
        "training_plan": sha256(run / "experiment-plan.json"), "manifest": inv["manifest_sha256"],
        "cache_index": inv["cache_index_sha256"],
        **{key: sha256(ROOT / filename) for key, filename in AUDIT_SOURCES.items()}}
    if any(bindings.get(key) != digest for key, digest in expected.items()):
        raise ValueError("Reference audit binds different or changed evaluation/data/source artifacts")
    data_run = Path(inv["manifest_path"]).resolve().parent.parent
    if bindings["optimization_contract"] != sha256(data_run / "optimization-contract.json"):
        raise ValueError("Frozen optimization contract differs from audited reference")
    plan = json.loads(plan_path.read_text()); results = json.loads(results_path.read_text())
    rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()]
    if audit.get("windows") != len(sample_ids) or audit.get("rows") != len(rows):
        raise ValueError("Reference audit population differs")
    if results["plan"] != plan or results["rows"] != rows or results.get("selection_is_final_test_authorization") is not False:
        raise ValueError("Reference plan, results, rows or development-only status differ")
    if set(plan["code_sha256"]) != set(EVAL_SOURCES):
        raise ValueError("Reference must be the original main evaluator, not a chained extension")
    if any(sha256(ROOT / name) != digest for name, digest in plan["code_sha256"].items()):
        raise ValueError("Reference evaluator source changed")
    if (plan["sampling_steps"], plan["cfg"], plan["seed"], plan["metric_frames"]) != (8, 1., 17, list(range(1, 9))):
        raise ValueError("Reference sampling, noise or future-frame metric contract differs")
    if any(plan[key] != inv[key] for key in ("manifest_sha256", "cache_index_sha256")):
        raise ValueError("Reference development data or cache differs")
    if sorted(s["sample_id"] for s in plan["samples"]) != sorted(sample_ids):
        raise ValueError("Reference does not cover exactly the same 32 new-development windows")
    for row in plan["samples"]:
        source = inv["data_rows"][row["sample_id"]]
        if row["partition"] != "dev" or any(row[key] != source[key] for key in ("route", "recording_day")):
            raise ValueError("Reference includes a different cohort or non-development sample")
    if plan["incumbent"]["checkpoint"]["sha256"] != incumbent_history["checkpoint"]["sha256"]:
        raise ValueError("Reference incumbent checkpoint differs")
    if (plan["incumbent"]["training_recording_days"] != incumbent_history["training_recording_days"]
            or audit["incumbent_ancestry"]["checkpoint"]["sha256"] != incumbent_history["checkpoint"]["sha256"]):
        raise ValueError("Reference incumbent ancestry differs")
    reference_steps = [candidate["step"] for candidate in plan["checkpoints"]]
    training_audit_path = run / f"training-audit-0-{max(reference_steps)}.json"
    if sha256(training_audit_path) != bindings["training_audit"]:
        raise ValueError("Reference training audit changed")
    training_audit = json.loads(training_audit_path.read_text())
    if training_audit["status"] != "passed":
        raise ValueError("Reference training audit did not pass")
    modes = [*BASELINES, *[f"lora{c['step']}_scale{scale}" for c in plan["checkpoints"] for scale in plan["scales"]]]
    validate_row_coverage(rows, sample_ids, modes)
    lookup = {(row["sample_id"], row["mode"]): row for row in rows}
    files = {(row["sample_id"], row["mode"]): row for row in results["raw_files"]}
    if len(files) != len(results["raw_files"]) or set(files) != set(lookup):
        raise ValueError("Reference raw inventory differs from its rows")
    baselines, raw_files = [], []
    for sid in sample_ids:
        truth = f"raw/{sid}__truth.npz"
        if sha256(safe_raw(directory, truth)) != audit["raw_artifact_sha256"].get(truth):
            raise ValueError("Audited reference truth bytes changed")
        raw_files.append({"file": truth, "sha256": audit["raw_artifact_sha256"][truth]})
        source = inv["data_rows"][sid]
        for mode in BASELINES:
            row, raw = lookup[sid, mode], files[sid, mode]
            if row["partition"] != "dev" or any(row[key] != source[key] for key in ("route", "recording_day")):
                raise ValueError("Baseline row identity differs from new development")
            if row["evaluated_frame_indices"] != list(range(1, 9)):
                raise ValueError("Baseline metrics include the observed frame")
            for metric in ("lpips", "ssim", "psnr_db"):
                values = row[metric + "_per_frame"]
                if len(values) != 8 or not np.isfinite(values).all() or abs(np.mean(values) - row[metric]) > 1e-12:
                    raise ValueError("Baseline metric values are nonfinite or inconsistent")
            if mode != "repeat_current":
                if re.fullmatch(r"[0-9a-f]{64}", row.get("noise_sha256", "")) is None:
                    raise ValueError("Baseline Gaussian noise hash is invalid")
                meta = row["condition_metadata"]
                if (meta["units_per_meter"], meta["feature_mode"]) != ((.01, "correct") if mode == "incumbent" else (0., "none")):
                    raise ValueError("Baseline checkpoint/conditioning role differs")
            relative = row["raw_file"]; digest = sha256(safe_raw(directory, relative))
            if (raw["file"] != relative or digest != row["raw_sha256"] or digest != raw["sha256"]
                    or digest != audit["raw_artifact_sha256"].get(relative)):
                raise ValueError("Reference baseline bytes differ from rows/inventory/audit")
            baselines.append(copy.deepcopy(row)); raw_files.append({"file": relative, "sha256": digest})
    return {"directory": str(directory), "audit_sha256": sha256(audit_path),
        "plan_sha256": expected["plan"], "results_sha256": expected["results"], "rows_sha256": expected["rows"],
        "reference_steps": reference_steps, "baseline_rows": baselines, "raw_files": raw_files,
        "metric": results["metric"], "incumbent": plan["incumbent"]}


def copy_verified(source, destination, digest):
    """Copy immutable bytes, preserving the original file against later writes."""
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError("Refuse to overwrite a copied baseline artifact")
    if sha256(source) != digest:
        raise ValueError("Reference changed before baseline copying")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    shutil.copyfile(source, temporary)
    if sha256(temporary) != digest:
        raise ValueError("Copied baseline hash differs")
    os.replace(temporary, destination)


def reused_rows(reference):
    values = []
    for original in reference["baseline_rows"]:
        row = copy.deepcopy(original)
        row["measurement_origin"] = "copied_from_audited_reference"
        row["generation_timing_is_current_run"] = False
        row["reference_provenance"] = {key: reference[key] for key in
            ("directory", "audit_sha256", "plan_sha256", "results_sha256", "rows_sha256")}
        values.append(row)
    return values


def candidate_schedule(samples, checkpoints, scales, *, load_candidate, predict, record):
    if not samples or any(sample["partition"] != "dev" for sample in samples):
        raise ValueError("Candidate generation is new-development-only")
    for sample in samples:
        require_dev(sample)
    validate_request([c["step"] for c in checkpoints], scales)
    for checkpoint in checkpoints:
        load_candidate(checkpoint)
        for scale in scales:
            mode = f"lora{checkpoint['step']}_scale{scale}"
            for sample in samples:
                record(sample, mode, *predict(sample, scale))


def main():
    args = parser().parse_args(); validate_request(args.steps, args.scales); setup()
    out = args.out or args.run / ("dev-extension-" + "-".join(map(str, args.steps)))
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Preserve prior evaluation outputs")
    inv = inventory(args.data_run, partitions={"dev"})
    manifest = json.loads(Path(inv["manifest_path"]).read_text())
    ids = newdev_ids(inv, manifest)
    dev_days = {inv["data_rows"][sid]["recording_day"] for sid in ids}; base_hash = sha256(BASE)
    checkpoints = [validate_candidate(args.run / f"training/checkpoint-{step}.pt", step,
        args.run, inv, dev_days, base_hash) for step in args.steps]
    if any(c["lora_configuration"] != checkpoints[0]["lora_configuration"] for c in checkpoints):
        raise ValueError("Requested checkpoints have different LoRA contracts")
    incumbent_path = ROOT / "runs/miniworld-motion-20261207/training/checkpoint-1000.pt"
    incumbent = checkpoint_training_info(incumbent_path, base_hash)
    assert_days_disjoint(incumbent["training_recording_days"], dev_days)
    reference = validate_reference(args.reference, args.run, inv, ids, incumbent)
    if min(args.steps) <= max(reference["reference_steps"]):
        raise ValueError("Extension checkpoints must be later than every reference candidate")
    if sha256(VAE) != inv["cache_index"]["identity"]["vae_sha256"]:
        raise ValueError("Frozen VAE identity differs from audited data cache")
    samples = [load_sample(args.data_run, inv, sid) for sid in ids]
    out.mkdir(parents=True, exist_ok=True)
    plan = {"command": shlex.join([sys.executable, *sys.argv]),
        "samples": [{k: s[k] for k in ("sample_id", "route", "recording_day", "partition")} for s in samples],
        "manifest_sha256": inv["manifest_sha256"], "cache_index_sha256": inv["cache_index_sha256"],
        "checkpoints": checkpoints, "incumbent": incumbent, "scales": args.scales,
        "sampling_steps": 8, "cfg": 1., "seed": 17, "metric_frames": list(range(1, 9)),
        "aggregation": "Future frames within window; windows within route; equal route means",
        "quality_scope": "New-development later-checkpoint tuning only; no test access/release or final success claim",
        "selection_scope": "Only the requested new checkpoints and two scales; older candidate quality remains in the reference",
        "timing_scope": "Candidate generation preserves original generate timing, including RGB concatenation/conversion/CPU transfer. Copied baselines retain historical timings and are not current-run speed measurements. CPU metrics/I/O are excluded from generation_seconds.",
        "baseline_order": "Copy all 96 audited baseline rows and 128 raw/truth files before installing LoRA; never regenerate baselines",
        "reference": {key: value for key, value in reference.items() if key not in ("baseline_rows", "raw_files", "metric", "incumbent")},
        "baseline_reuse": "Byte-identical copies of original NPZ plus full rows with explicit historical timing/source markers",
        "warmup": "One complete first-candidate generation at first scale, excluded from rows; no baseline GPU generation",
        "code_sha256": {name: sha256(ROOT / name) for name in SOURCES}}
    atomic_json(out / "plan.json", plan)
    for item in reference["raw_files"]:
        copy_verified(safe_raw(reference["directory"], item["file"]), out / item["file"], item["sha256"])
    rows = reused_rows(reference)
    saved = [{"sample_id": r["sample_id"], "mode": r["mode"], "file": r["raw_file"], "sha256": r["raw_sha256"]} for r in rows]
    engine = MotionEngine(inv); engine.vae.dtype = torch.float32
    if engine.metric_identity != reference["metric"]:
        raise ValueError("Current LPIPS metric identity differs from copied baseline metrics")
    cfg = checkpoints[0]["lora_configuration"]
    lora = inject_attention_lora(engine.model, rank=cfg["rank"], alpha=cfg["alpha"])
    if lora.configuration() != cfg:
        raise ValueError("Installed LoRA configuration differs")

    def load_candidate(checkpoint):
        if sha256(checkpoint["path"]) != checkpoint["sha256"]:
            raise ValueError("Candidate checkpoint changed")
        state = torch.load(checkpoint["path"], map_location="cpu", weights_only=True)
        lora.load_state_dict(state["lora"], strict=True)
        engine.states["motion"] = state["adapter"]; engine.active = None; engine.model.eval()

    def record(sample, mode, pred, latents, timing):
        sid = sample["sample_id"]
        baseline_noise = {row["noise_sha256"] for row in reference["baseline_rows"]
                          if row["sample_id"] == sid and row["mode"] != "repeat_current"}
        if baseline_noise != {timing["noise_sha256"]}:
            raise ValueError("New candidate Gaussian noise differs from audited baselines")
        path = out / "raw" / f"{sid}__{mode}.npz"
        atomic_npz(path, prediction=pred, latents=latents.detach().float().cpu().numpy())
        row = {**{k: sample[k] for k in ("sample_id", "route", "recording_day", "partition")},
            "mode": mode, **score_prediction(engine.metric, pred, sample["rgb"].numpy()), **timing,
            "measurement_origin": "generated_in_this_extension", "generation_timing_is_current_run": True,
            "raw_file": str(path.relative_to(out)), "raw_sha256": sha256(path)}
        rows.append(row); saved.append({"sample_id": sid, "mode": mode, "file": row["raw_file"], "sha256": row["raw_sha256"]})
        log.write(json.dumps(row) + "\n"); log.flush()
        progress = {"completed_rows": len(rows), "reused_baseline_rows": 96,
            "new_candidate_rows": len(rows) - 96, "expected_new_rows": len(samples) * len(checkpoints) * len(args.scales),
            "last": {key: row[key] for key in ("sample_id", "mode", "lpips", "ssim")}}
        atomic_json(out / "progress.json", progress); print(json.dumps(progress), flush=True)

    with (out / "rows.jsonl").open("x") as log:
        for row in rows:
            log.write(json.dumps(row) + "\n")
        log.flush()
        load_candidate(checkpoints[0])
        _, _, warm = generate(engine, samples[0], 8, 1., args.scales[0])
        atomic_json(out / "warmup.json", warm)
        candidate_schedule(samples, checkpoints, args.scales, load_candidate=load_candidate,
            predict=lambda sample, scale: generate(engine, sample, 8, 1., scale), record=record)
    candidates = [f"lora{c['step']}_scale{scale}" for c in checkpoints for scale in args.scales]
    validate_row_coverage(rows, ids, [*BASELINES, *candidates]); summary = summarize(rows)
    chosen = min(candidates, key=lambda name: (summary[name]["lpips"],
        int(name.split("_scale")[0][4:]), float(name.split("_scale")[1])))
    first_per_route = {}
    for sample in samples:
        first_per_route.setdefault(sample["route"], sample["sample_id"])
    for sid in first_per_route.values():
        with np.load(out / "raw" / f"{sid}__truth.npz", allow_pickle=False) as data:
            arrays = {"truth": data["truth"].copy()}
        for mode in (*BASELINES, chosen):
            with np.load(out / "raw" / f"{sid}__{mode}.npz", allow_pickle=False) as data:
                arrays[mode] = data["prediction"].copy()
        contact(out / f"{sid}-contact.png", arrays)
    atomic_json(out / "results.json", {"plan": plan, "summary": summary, "rows": rows,
        "selected_by_dev_lpips": chosen, "selected": summary[chosen], "selection_is_final_test_authorization": False,
        "raw_files": saved, "environment": environment(), "metric": engine.metric_identity,
        "reused_baseline_rows": 96, "newly_generated_candidate_rows": len(rows) - 96,
        "baseline_timings_are_historical": True, "cross_session_latency_comparison_valid": False})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
