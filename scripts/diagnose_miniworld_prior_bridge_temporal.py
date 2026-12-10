"""Fixed CPU temporal/detail diagnostics for the audited newdev32 A/B run.

Descriptive only: high-frequency energy and RGB change are not motion/blur
ground truth, and these diagnostics neither replace nor add a quality gate.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time
import numpy as np
from scipy.ndimage import gaussian_filter

MODES = ("repeat_current", "incumbent", "lora500_scale0.01", "low_t1024_rho0.5", "bridge1024_rho0.5")
ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""): h.update(block)
    return h.hexdigest()


def rgb(path, field):
    with np.load(path, allow_pickle=False) as values: value = values[field].copy()
    if value.dtype != np.uint8 or value.shape != (9,256,448,3): raise ValueError("Unexpected saved RGB schema")
    return value.astype(np.float32) / np.float32(255.)


def mean_square(value):
    # Float32 signal arithmetic and Float64 summation only.
    return np.mean(np.square(value), axis=(1,2,3), dtype=np.float64)


def high_frequency(video):
    # No time/channel blur. Spatial kernel radius is truncate*sigma=8 pixels.
    low = gaussian_filter(video, sigma=(0.,2.,2.,0.), mode="reflect", truncate=4., output=np.float32)
    return video - low


def descriptors(video, truth, truth_high):
    high = high_frequency(video)[1:]
    change = np.sqrt(mean_square(video[1:] - truth[:1]))
    truth_change = np.sqrt(mean_square(truth[1:] - truth[:1]))
    return {"high_frequency_energy": mean_square(high),
        "high_frequency_error_mse": mean_square(high - truth_high[1:]),
        "rgb_change_from_observed_rms": change,
        "rgb_change_amplitude_signed_error": change - truth_change,
        "rgb_change_amplitude_absolute_error": np.abs(change - truth_change)}


def aggregate(records, truth_record):
    curves = {name: np.mean([row[name] for row in records], axis=0) for name in records[0]}
    # Ratio of means, not mean of potentially unstable per-window ratios.
    curves["high_frequency_energy_ratio_to_truth"] = curves["high_frequency_energy"] / truth_record["high_frequency_energy"]
    curves["rgb_change_ratio_to_truth"] = curves["rgb_change_from_observed_rms"] / truth_record["rgb_change_from_observed_rms"]
    means = {name: float(np.mean(values)) for name, values in curves.items()
             if name not in ("high_frequency_energy_ratio_to_truth", "rgb_change_ratio_to_truth")}
    means["high_frequency_energy_ratio_to_truth"] = means["high_frequency_energy"] / float(np.mean(truth_record["high_frequency_energy"]))
    means["rgb_change_ratio_to_truth"] = means["rgb_change_from_observed_rms"] / float(np.mean(truth_record["rgb_change_from_observed_rms"]))
    return {"per_future_frame": {name: values.tolist() for name,values in curves.items()}, "future1_to8_mean": means}


def run(directory):
    started = time.monotonic(); directory = Path(directory).resolve(); out = directory / "temporal-diagnostics.json"
    if out.exists(): raise FileExistsError("Preserve the existing diagnostic artifact")
    result_path, audit_path, plan_path = (directory / n for n in ("results.json", "audit.json", "plan.json"))
    result, audit = json.loads(result_path.read_text()), json.loads(audit_path.read_text())
    if audit["status"] != "passed" or audit["schema"] != "miniworld-prior-bridge-development-audit-v1":
        raise ValueError("Require the completed independent A/B audit")
    for key,file in (("results", result_path),("plan",plan_path),("rows",directory/"rows.jsonl")):
        if digest(file) != audit["source_sha256"][key]: raise ValueError("Audited artifact changed")
    if digest(ROOT/"scripts/audit_miniworld_prior_bridge_evaluation.py") != audit["source_sha256"]["audit_code"]:
        raise ValueError("Prior audit implementation changed")
    plan = json.loads(plan_path.read_text()); samples = plan["samples"]
    if plan != result["plan"] or len(samples) != 32 or any(s["partition"] != "dev" for s in samples):
        raise ValueError("Only the audited newdev32 cohort is permitted")
    lookup = {(r["sample_id"],r["mode"]):r for r in result["rows"]}
    routes = sorted({s["route"] for s in samples}); data = {route:{mode:[] for mode in ("truth",*MODES)} for route in routes}
    if len(routes) != 4: raise ValueError("Require precisely four fixed routes")
    raw_hashes = {}; metric_names = ("lpips","ssim"); windows_by_route = {}
    for number,sample in enumerate(samples,1):
        sid,route = sample["sample_id"],sample["route"]
        truth_relative = f"raw/{sid}__truth.npz"; truth_path = directory/truth_relative
        truth_hash = digest(truth_path)
        if truth_hash != audit["raw_artifact_sha256"][truth_relative]: raise ValueError("Audited truth changed")
        raw_hashes[truth_relative] = truth_hash; truth = rgb(truth_path,"truth"); truth_high = high_frequency(truth)
        data[route]["truth"].append(descriptors(truth,truth,truth_high))
        windows_by_route.setdefault(route,[]).append(sid)
        for mode in MODES:
            row = lookup[sid,mode]; relative = f"raw/{sid}__{mode}.npz"; path = directory/relative; checksum = digest(path)
            if row["partition"] != "dev" or row["route"] != route or row["raw_file"] != relative:
                raise ValueError("Prediction identity differs")
            if checksum != row["raw_sha256"] or checksum != audit["raw_artifact_sha256"][relative]:
                raise ValueError("Audited prediction changed")
            raw_hashes[relative] = checksum; prediction = rgb(path,"prediction")
            values = descriptors(prediction,truth,truth_high)
            for metric in metric_names:
                v = np.asarray(row[metric+"_per_frame"],dtype=np.float64)
                if v.shape != (8,) or not np.isfinite(v).all() or row["evaluated_frame_indices"] != list(range(1,9)):
                    raise ValueError("Audited future metric curve differs")
                values[metric] = v
            data[route][mode].append(values)
        if number%8 == 0: print({"processed_dev_windows":number},flush=True)
    per_route = {}; route_table = []
    for route in routes:
        if len(windows_by_route[route]) != 8: raise ValueError("Unequal declared route coverage")
        truth_curve = {k:np.mean([r[k] for r in data[route]["truth"]],axis=0) for k in data[route]["truth"][0]}
        if np.any(truth_curve["high_frequency_energy"] <= 0) or np.any(truth_curve["rgb_change_from_observed_rms"] <= 0):
            raise ValueError("Ratio denominator must be positive on every route/frame")
        per_route[route] = {"windows":8,"sample_ids":windows_by_route[route],"truth":aggregate(data[route]["truth"],truth_curve),
                            "modes":{m:aggregate(data[route][m],truth_curve) for m in MODES}}
        for mode in MODES:
            route_table.append({"route":route,"mode":mode,**per_route[route]["modes"][mode]["future1_to8_mean"]})
    overall_truth = {k:np.mean([per_route[r]["truth"]["per_future_frame"][k] for r in routes],axis=0)
                     for k in data[routes[0]]["truth"][0]}
    overall = {}
    for mode in MODES:
        # Each record is a route mean, so each route has weight 1/4.
        route_records = [{k:np.asarray(per_route[r]["modes"][mode]["per_future_frame"][k])
                          for k in data[r][mode][0]} for r in routes]
        overall[mode] = aggregate(route_records,overall_truth)
    output = {"schema":"miniworld-prior-bridge-temporal-diagnostics-v1","status":"complete",
        "created_utc":datetime.now(timezone.utc).isoformat(),"elapsed_seconds":time.monotonic()-started,
        "windows":32,"routes":4,"future_frame_indices":list(range(1,9)),"future_times_seconds":[i/10 for i in range(1,9)],
        "modes":list(MODES),"overall_equal_route":overall,
        "overall_truth":{"per_future_frame":{k:v.tolist() for k,v in overall_truth.items()},
                         "future1_to8_mean":{k:float(np.mean(v)) for k,v in overall_truth.items()}},
        "per_route":per_route,"route_table":route_table,
        "algorithm":{"RGB":"Saved lossless uint8 RGB -> FP32 [0,1]; no resize, alignment, color-space conversion or exposure correction",
            "high_frequency":"R(X)=X-Gaussian(X), sigma=2 pixels spatially, truncate=4 (radius8), reflect boundary, no temporal/channel smoothing, FP32 filter/output",
            "high_frequency_energy":"Mean over H,W,RGB of R(X)^2, then equal window means at each future frame",
            "high_frequency_error_mse":"Mean over H,W,RGB of (R(prediction)-R(truth))^2 at the same future frame",
            "RGB_change":"sqrt(mean((X_t-truth_frame0)^2)); current observation is always real truth_frame0, including generated arms",
            "change_error":"predicted change RMS minus truth change RMS; also absolute amplitude difference; not optical flow/displacement",
            "numeric":"FP32 RGB/filter/subtraction/squares; FP64 mean accumulation and aggregate curves",
            "ratios":"Ratio of aggregated energies or amplitudes; scalar ratio uses future1..8 mean numerator/denominator",
            "LPIPS_SSIM":"Reuse exactly the per-frame values bound by the passing evaluation audit; no network re-execution in this diagnostic",
            "aggregation":"Eight windows per complete route; then four equally weighted route means; scalar table averages future frames1..8",
            "quality_gate":"None: fixed descriptive diagnostics only"},
        "source_sha256":{"audit":digest(audit_path),"results":digest(result_path),"plan":digest(plan_path),
            "rows":digest(directory/"rows.jsonl"),"diagnostic_code":digest(Path(__file__))},
        "raw_artifact_sha256":raw_hashes,"environment":{"numpy":np.__version__,"scipy":importlib.metadata.version("scipy")},
        "test_images_or_predictions_read":False,"gpu_used":False,"new_gate_added":False,
        "limitations":"Lower residual energy is consistent with attenuated fine detail but can also reflect scene content, geometry, reconstruction or noise differences. RGB change measures photometric variation, not physical motion: illumination, blur, decoder reconstruction error and misalignment contribute. High-frequency error is alignment-sensitive. These four-route development comparisons cannot establish why an arm differs, prove motion over/underprediction or replace the frozen quality gate."}
    out.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"status":"complete","path":str(out),"bytes":out.stat().st_size,
        "overall":{m:v["future1_to8_mean"] for m,v in overall.items()}},indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run",type=Path,required=True)
    run(p.parse_args().run)
