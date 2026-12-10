"""Independent CPU audit of later candidates plus byte-identical old baselines.

The frozen main development auditor remains unchanged. This wrapper first
checks the extension-specific provenance and historical timing contracts, then
uses that auditor for all rows, raw RGB/latents, causal inputs and bootstrap.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import torch
from audit_miniworld_lora_common import ROOT, Checks, digest, resolve
from audit_miniworld_lora_evaluation import audit as audit_main_structure

BASELINES = ("repeat_current", "incumbent", "frozen_base")
BASELINE_EXTRA = {"measurement_origin", "generation_timing_is_current_run", "reference_provenance"}


def check_reused_row(row, original, provenance, check):
    check(row.get("measurement_origin") == "copied_from_audited_reference", "Baseline origin marker differs")
    check(row.get("generation_timing_is_current_run") is False, "Historical baseline time marked current")
    check(row.get("reference_provenance") == provenance, "Baseline reference provenance differs")
    check({key: value for key, value in row.items() if key not in BASELINE_EXTRA} == original,
          "Reused baseline differs from original row or historical metric/time")


def check_generated_row(row, check):
    check(row.get("measurement_origin") == "generated_in_this_extension", "Candidate origin marker differs")
    check(row.get("generation_timing_is_current_run") is True, "Candidate timing not marked current")
    check("reference_provenance" not in row, "Generated candidate falsely claims copied-baseline provenance")


def audit_extension(run, out):
    started = time.monotonic(); check = Checks(); run, out = resolve(run), resolve(out)
    plan = json.loads((out / "plan.json").read_text()); results = json.loads((out / "results.json").read_text())
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines() if line.strip()]
    check(results["plan"] == plan and results["rows"] == rows, "Extension plan/results/log differ")
    reference = plan["reference"]; directory = resolve(reference["directory"])
    check(directory.resolve() != out.resolve(), "Reference cannot be the extension itself")
    ref_files = {"audit": directory / "audit.json", "plan": directory / "plan.json",
                 "results": directory / "results.json", "rows": directory / "rows.jsonl"}
    for key, path in ref_files.items():
        check(digest(path) == reference[key + "_sha256"], f"Reference {key} changed")
    old_audit, old_plan, old_results = (json.loads(ref_files[key].read_text()) for key in ("audit", "plan", "results"))
    old_rows = [json.loads(line) for line in ref_files["rows"].read_text().splitlines() if line.strip()]
    check(old_audit["schema"] == "miniworld-lora-development-audit-v1" and old_audit["status"] == "passed", "Reference is not a passed main audit")
    check(old_audit["test_images_or_predictions_read"] is False and old_audit["baselines_completed_before_LoRA_installation_schedule"] is True, "Reference contamination/access contract differs")
    check(old_results["plan"] == old_plan and old_results["rows"] == old_rows, "Reference plan/results/rows differ")
    for key in ("plan", "results", "rows"):
        check(old_audit["source_sha256"][key] == digest(ref_files[key]), "Reference audit no longer binds reference artifacts")
    for key, filename in (("audit_code", "scripts/audit_miniworld_lora_evaluation.py"),
                          ("audit_common", "scripts/audit_miniworld_lora_common.py"),
                          ("observation_guard", "scripts/audit_miniworld_matched_evaluation.py")):
        check(old_audit["source_sha256"][key] == digest(ROOT / filename), "Original audit source changed")
    check(old_audit["source_sha256"]["training_plan"] == digest(run / "experiment-plan.json"), "Reference belongs to another training plan")
    for key in ("manifest_sha256", "cache_index_sha256"):
        check(old_plan[key] == plan[key], "Extension/reference data identity differs")
    check(old_plan["samples"] == plan["samples"], "Extension/reference development cohort differs")
    check(old_plan["incumbent"] == plan["incumbent"], "Extension/reference incumbent ancestry differs")
    old_steps = [c["step"] for c in old_plan["checkpoints"]]
    check(reference["reference_steps"] == old_steps and min(c["step"] for c in plan["checkpoints"]) > max(old_steps), "Extension steps are not later than reference")
    check(all(c["step"] in (2000, 4000) for c in plan["checkpoints"]) and set(plan["scales"]) == {0., .01} and len(plan["scales"]) == 2, "Extension candidate/scale contract differs")
    old_training_audit = run / f"training-audit-0-{max(old_steps)}.json"
    check(digest(old_training_audit) == old_audit["source_sha256"]["training_audit"], "Original training audit changed")
    check(results["metric"] == old_results["metric"], "New and copied metric identities differ")
    check(results["baseline_timings_are_historical"] is True and results["cross_session_latency_comparison_valid"] is False,
          "Extension incorrectly represents historical timing as a fresh latency comparison")
    ids = [row["sample_id"] for row in plan["samples"]]
    old_lookup = {(r["sample_id"], r["mode"]): r for r in old_rows}
    lookup = {(r["sample_id"], r["mode"]): r for r in rows}
    check(len(lookup) == len(rows), "Duplicate extension rows")
    copied = [row for row in rows if row["mode"] in BASELINES]
    generated = [row for row in rows if row["mode"] not in BASELINES]
    check(len(copied) == results["reused_baseline_rows"] == len(ids)*3 == 96, "Copied baseline count differs")
    check(len(generated) == results["newly_generated_candidate_rows"] == len(ids)*len(plan["checkpoints"])*2, "Generated candidate count differs")
    provenance = {key: reference[key] for key in ("directory", "audit_sha256", "plan_sha256", "results_sha256", "rows_sha256")}
    copied_hashes = {}; independent_copies = 0
    for sid in ids:
        paths = [f"raw/{sid}__truth.npz"]
        for mode in BASELINES:
            row, original = lookup[sid, mode], old_lookup[sid, mode]
            check_reused_row(row, original, provenance, check)
            paths.append(row["raw_file"])
        for relative in paths:
            source, destination = directory / relative, out / relative
            check(source.resolve().is_relative_to((directory / "raw").resolve()) and destination.resolve().is_relative_to((out / "raw").resolve()), "Copied path escaped raw directory")
            checksum = digest(destination)
            check(checksum == digest(source) == old_audit["raw_artifact_sha256"][relative], "Copied baseline/truth bytes differ")
            a, b = source.stat(), destination.stat()
            check((a.st_dev, a.st_ino) != (b.st_dev, b.st_ino), "Copied baseline aliases original file")
            independent_copies += 1; copied_hashes[relative] = checksum
    for row in generated:
        check_generated_row(row, check)
        for mode in ("incumbent", "frozen_base"):
            check(row["noise_sha256"] == old_lookup[row["sample_id"], mode]["noise_sha256"], "New candidate Gaussian noise differs from original baseline")
    # Runs all common numeric, ancestry, input, latent, metric and 10000-route-bootstrap checks.
    common = audit_main_structure(run, out, bootstrap_draws=10000)
    common.update(schema="miniworld-lora-extension-development-audit-v1",
                  created_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-started,
                  checks=common["checks"]+check.count, extension_specific_checks=check.count,
                  reused_baseline_exact=True, copied_baseline_rows=len(copied), byte_identical_copied_files=independent_copies,
                  newly_generated_candidate_rows=len(generated), baseline_timings_are_historical=True,
                  cross_session_latency_comparison_valid=False,
                  reference_binding=provenance, copied_artifact_sha256=copied_hashes)
    common["source_sha256"]["extension_audit_code"] = digest(__file__)
    common["generation_timing"] = {mode: {**value, "measurement_origin": "copied_from_audited_reference" if mode in BASELINES else "generated_in_this_extension",
                                         "generation_timing_is_current_run": mode not in BASELINES}
                                   for mode, value in common["generation_timing"].items()}
    common["limitations"] += " Copied baseline times are historical; their difference from newly generated candidate times is not a controlled current-session speed measurement."
    return common


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True);parser.add_argument("--out", type=Path, required=True)
    args=parser.parse_args();torch.set_num_threads(2)
    output=audit_extension(args.run,args.out)
    (resolve(args.out)/"audit.json").write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps({k:output[k] for k in ("status","checks","rows","windows","copied_baseline_rows","byte_identical_copied_files","newly_generated_candidate_rows","selected_candidate","elapsed_seconds")}),flush=True)


if __name__=="__main__":main()
