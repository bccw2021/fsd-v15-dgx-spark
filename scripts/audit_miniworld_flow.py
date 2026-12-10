"""Audit old-dev causal-flow artifacts without loading any new holdout data."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from miniworld_flow_prior import estimate_backward_flow, extrapolate_flow


ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"runs/miniworld-optimize-20261207/flow-diagnostic"


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    checks=0
    def check(value,message):
        nonlocal checks
        if not value: raise AssertionError(message)
        checks+=1
    plan=json.loads((OUT/"plan.json").read_text())
    metrics=json.loads((OUT/"metrics.json").read_text())
    env=json.loads((OUT/"environment.json").read_text())
    check(metrics["status"]=="complete","Completed artifact")
    for key,name in (("plan_sha256","plan.json"),("environment_sha256","environment.json"),
                     ("metric_identity_sha256","metric-identity.json"),("rows_sha256","rows.jsonl"),
                     ("opencv_installation_sha256","opencv-installation.json")):
        check(metrics[key]==digest(OUT/name),"Bound artifact "+name)
    for name,expected in metrics["source_sha256"].items():
        check(digest(ROOT/name)==expected==plan["source_sha256"][name],"Source identity "+name)
    check(env["device"]=="cpu" and env["cuda_visible_devices"]=="" and env["cuda_available"] is False,"Explicit CPU-only device")
    check(env["opencv_opencl_enabled"] is False and env["opencv_threads"]==1,"CPU-only one-thread OpenCV")
    install=json.loads((OUT/"opencv-installation.json").read_text())
    check(install["package_version"]=="4.12.0.88" and install["dependencies_installed"] is False,"Pinned isolated package")
    wheel=ROOT/".deps/miniworld-cv/wheels"/Path(install["path"]).name
    check(digest(wheel)==install["sha256"],"Original wheel identity")
    manifest=json.loads((ROOT/"runs/miniworld-motion-20261207/data/manifest.json").read_text())
    dev={row["sample_id"]:row for row in manifest["samples"] if row["eval_partition"]=="dev"}
    check(set(plan["sample_ids"])==set(dev) and len(dev)==16,"Exact old dev membership")
    rows=metrics["rows"]; keyed={(row["sample_id"],row["time_gain"]):row for row in rows}
    check(len(rows)==len(keyed)==64,"64 unique sample/gain pairs")
    check(set(keyed)=={(sid,gain) for sid in dev for gain in plan["time_gains"]},"Predeclared grid complete")
    check([json.loads(line) for line in (OUT/"rows.jsonl").read_text().splitlines()]==rows,"JSONL matches metrics")
    old_geometry=json.loads((ROOT/"runs/miniworld-optimize-20261207/geometry-diagnostic/metrics.json").read_text())
    old_repeats={row["sample_id"]:row for row in old_geometry["rows"] if row["translation_gain"]==0}
    for row in rows:
        check(row["partition"]=="dev" and row["route"]==dev[row["sample_id"]]["route"],"Row identity")
        check(row["evaluated_frame_indices"]==list(range(1,9)),"Only future 1..8 scored")
        meta=row["flow_metadata"]
        check(meta["query_offsets_s"]==[i/10 for i in range(9)] and meta["time_gain"]==row["time_gain"],"Configured times and gain")
        check(meta["flow_source_history_indices"]==[3,2] and max(meta["flow_source_time_s"])<=meta["cutoff_timestamp_s"]+1e-6,"Historical flow provenance")
        check(meta["farneback_parameters"]==plan["farneback_parameters"],"Frozen Farneback parameters")
        for key in ("psnr_db","ssim","lpips"):
            check(np.isfinite(row[key]) and abs(row[key]-np.mean(row[key+"_per_frame"]))<1e-12,"Metric frame mean")
            if row["time_gain"]==0:
                check(abs(row[key]-old_repeats[row["sample_id"]][key])<1e-12,"Repeat baseline matches independent prior run")
    for summary in metrics["summaries"]:
        groups=defaultdict(list)
        for row in rows:
            if row["time_gain"]==summary["time_gain"]: groups[row["route"]].append(row)
        for key in ("psnr_db","ssim","lpips","future_valid_fraction","flow_estimate_seconds","renderer_seconds","cpu_estimate_plus_renderer_seconds"):
            expected=np.mean([np.mean([row[key] for row in values]) for values in groups.values()])
            check(abs(expected-summary["equal_route_mean"][key])<1e-12,"Equal-route aggregate")
    best=min(metrics["summaries"],key=lambda row:(row["equal_route_mean"]["lpips"],row["time_gain"]))
    check(best["time_gain"]==metrics["selected_time_gain"],"Predeclared selection")
    preview_ids={min(sid for sid in dev if dev[sid]["route"]==route) for route in {row["route"] for row in dev.values()}}
    check({item["sample_id"] for item in metrics["artifacts"]}==preview_ids,"Preselected previews")
    for item in metrics["artifacts"]: check(digest(OUT/item["file"])==item["sha256"],"Preview hash")
    max_psnr_error=0.
    for sid in sorted(preview_ids):
        original_path=ROOT/"runs/miniworld-motion-20261207/data"/dev[sid]["file"]
        check(digest(original_path)==dev[sid]["sha256"],"Original NPZ hash")
        with np.load(OUT/f"{sid}-frames.npz",allow_pickle=False) as saved,np.load(original_path,allow_pickle=False) as original:
            truth=saved["truth"]
            check(np.array_equal(truth,original["rgb"]),"Truth from original NPZ")
            sample={key:original[key].copy() for key in ("history_rgb","history_timestamp_s","cutoff_timestamp_s")}
            check(np.array_equal(sample["history_rgb"][-1],truth[0]),"Current source equals cutoff image")
            observation=estimate_backward_flow(sample)
            check(np.array_equal(observation["backward_flow_px"],saved["backward_flow_px"]),"Flow recomputed only from historical RGB")
            for gain in plan["time_gains"]:
                name="flow_"+f"{gain:g}".replace(".","p")
                prediction,raw,valid=saved[name],saved[name+"_raw"],saved[name+"_valid"]
                check(prediction.shape==truth.shape==(9,256,448,3) and prediction.dtype==np.uint8,"Image dimensions/type")
                check(valid.shape==(9,256,448) and valid.dtype==np.bool_,"Validity dimensions/type")
                check(np.array_equal(prediction[0],truth[0]),"Seed exact")
                check(np.array_equal(prediction,np.where(valid[...,None],raw,truth[0][None])),"Explicit current fill")
                recomputed=extrapolate_flow(observation,time_gain=gain)
                check(np.array_equal(prediction,recomputed["frames"]) and np.array_equal(valid,recomputed["valid"]),"Saved causal rollout reproducible")
                if gain==0: check(np.array_equal(prediction,np.repeat(truth[:1],9,axis=0)),"Zero gain repeats current")
                row=keyed[sid,gain]
                check(abs(valid[1:].mean()-row["future_valid_fraction"])<1e-12,"Coverage matches mask")
                a,b=prediction.astype(np.float32)/255,truth.astype(np.float32)/255
                psnr=-10*np.log10(np.maximum(((a[1:].astype(np.float64)-b[1:])**2).mean((1,2,3)),1e-12))
                error=float(np.max(np.abs(psnr-row["psnr_db_per_frame"]))); max_psnr_error=max(max_psnr_error,error)
                check(error<1e-10,"Independent PSNR")
    validation=json.loads((OUT/"validation.json").read_text())
    check(validation["exit_code"]==0 and "Ran 12 tests" in validation["output"] and "OK" in validation["output"],"12 causal-flow tests")
    result={"status":"passed","checks":checks,"unit_tests":12,"max_independent_psnr_error_db":max_psnr_error,
            "audit_source_sha256":digest(__file__),"metrics_sha256":digest(OUT/"metrics.json"),
            "command":"docker exec -e CUDA_VISIBLE_DEVICES= -w /work fsd-miniworld-single-20261207 .venvs/depth/bin/python scripts/audit_miniworld_flow.py",
            "scope":"64 old-dev rows and source/environment/wheel hashes; per-route aggregation; repeat baseline cross-run equality; four fixed previews with full causal flow/rollout reproduction, raw truth, masks/fill and independent PSNR; 12 CPU unit checks."}
    (OUT/"audit.json").write_text(json.dumps(result,indent=2)+"\n"); print(json.dumps(result))


if __name__=="__main__": main()
