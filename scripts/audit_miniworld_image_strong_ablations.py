"""Independent CPU audit of strong2048's three saved development interventions.

Recomputes 96x8 image scores and route bootstrap. Inspects actual saved CUDA
inputs; zero-motion geometry is checked structurally without claiming that
CPU/CUDA high-frequency trigonometry is bitwise identical.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from audit_miniworld_lora_common import ROOT, Checks, digest, resolve, code_hashes
from audit_miniworld_prior_bridge_evaluation import arrsha, read_npz, MARKERS
from audit_miniworld_image_strong_evaluation import bind_training_audits
from evaluate_miniworld_expanded import score_prediction, sample_seed
from evaluate_miniworld_lora_ablations import sample_provenance
from evaluate_miniworld_prior_bridge import WARM_MODES
from measure_miniworld_perceptual import load_metric, save_json

ARMS = ("zero_uve", "wrong_uve", "zero_motion")
BASELINES = ("repeat_current", "incumbent", "frozen_base")
METRICS = ("lpips", "ssim", "psnr_db")


def compare_tree(actual, expected, check):
    if isinstance(actual, dict):
        check(isinstance(expected, dict) and actual.keys() == expected.keys(), "Summary fields differ")
        for key in actual: compare_tree(actual[key], expected[key], check)
    elif isinstance(actual, list):
        check(isinstance(expected, list) and len(actual) == len(expected), "Summary list differs")
        for a, b in zip(actual, expected): compare_tree(a, b, check)
    elif isinstance(actual, float):
        check(np.isfinite(actual) and abs(actual - expected) < 2e-6, "Recomputed summary value differs")
    else: check(actual == expected, "Summary metadata differs")


def condition_hashes(c):
    return {"condition_sha256": arrsha(c), "pose_sha256": arrsha(c[:, :, :720]),
        "uve_sha256": arrsha(c[:, :, 720:1104]), "validity_sha256": arrsha(c[:, :, 1104:])}


def reference_origins(plan,ref,ref_audit,ids,check):
    """Independent exact main/supplemental boundary; weak history never enters output."""
    candidate_mode=plan["candidate_mode"]
    main = ref["rows"]; supplemental = ref["historical_weak_rows"]
    main_expected = {(sid,m) for sid in ids for m in (*WARM_MODES,"bridge2048_rho0.5",candidate_mode)}
    check(len(main)==320 and {(r["sample_id"],r["mode"]) for r in main}==main_expected,
          "Strong main320 is missing, duplicated or contaminated by supplemental weak rows")
    check(len(supplemental)==32 and sorted(r["sample_id"] for r in supplemental)==ids
          and all(r["mode"]=="image_auxiliary2048_rho0.5" for r in supplemental)
          and ref_audit["historical_weak_rows"]==32, "Reference weak32 boundary differs")
    check((plan["reference_main_rows"],plan["reference_supplemental_weak_rows"],plan["historical_weak_rows_copied"])
          == (320,32,0), "Supplemental historical rows were copied into ablations")
    check(ref_audit["historical_weak_comparison_verified"]["reference_binding"]==ref["plan"]["historical_weak_reference"]
          and ref_audit["historical_weak_comparison_verified"]["outside_frozen_baseline_matrix"] is True,
          "Strong supplemental audit binding differs")
    return {(r["sample_id"],r["mode"]):r for r in main if r["mode"] in (*WARM_MODES,candidate_mode)}


def audit(out):
    began = time.monotonic(); check = Checks(); out = resolve(out)
    if (out / "audit.json").exists(): raise FileExistsError("Preserve completed audit evidence")
    check(not torch.cuda.is_initialized(), "CPU audit must not initialize CUDA")
    plan = json.loads((out / "plan.json").read_text()); result = json.loads((out / "results.json").read_text())
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    check(result["plan"] == plan and result["rows"] == rows, "Plan/results/log disagree")
    check(json.loads((out / "progress.json").read_text()) == {"stage":"complete", "rows":384, "reused_rows":288, "new_rows":96}, "Incomplete evaluation")
    check((plan["schema"], plan["cohort"], plan["arms"], plan["metric_frames"], plan["seed"], plan["bootstrap_draws"], plan["bootstrap_seed"])
          == ("miniworld-image-strong-ablations-v1", "newdev32", list(ARMS), list(range(1,9)), 17, 10000, 17), "Unexpected ablation contract")
    check((plan["sampling_steps"], plan["cfg"], plan["rho"], plan["vae_dtype"]) == (8, 1., .5, "float32"), "Sampler contract differs")
    check(result["overall_passed"] is False and result["test_evaluated"] is False and result["selection_is_final_test_authorization"] is False, "Development claimed as final success")
    code_hashes(plan["code_sha256"], check)
    reference = resolve(plan["reference"]["directory"])
    for filename in ("plan.json", "results.json", "rows.jsonl", "progress.json", "input-files.json", "prior-encodings.json", "audit.json"):
        check(digest(reference / filename) == plan["reference"][filename.replace('.', '_') + '_sha256'], "Reference file changed")
    ref_audit = json.loads((reference / "audit.json").read_text()); ref = json.loads((reference / "results.json").read_text())
    check(ref_audit["status"] == "passed" and ref_audit["schema"] == "miniworld-image-strong-development-audit-v1", "Missing independently audited paired reference")
    for key, filename in (("plan","plan.json"),("results","results.json"),("rows","rows.jsonl"),("inputs","input-files.json"),("prior_encodings","prior-encodings.json")):
        check(ref_audit["source_sha256"][key] == digest(reference / filename), "Independent reference audit binding changed")
    check(ref_audit["source_sha256"]["audit_code"] == digest(Path(__file__).with_name("audit_miniworld_image_strong_evaluation.py")), "Reference audit source changed")
    training = bind_training_audits(ref["plan"], check)
    check(training == ref_audit["training_audit_bindings"], "Reference training audit bindings changed")
    candidate_mode = plan["candidate_mode"]
    check(candidate_mode == "image_strong2048_rho0.5" and plan["candidate"] == ref["plan"]["candidates"]["image_strong"], "Wrong selected checkpoint")
    data_run = out.parent; mp = data_run / "data/manifest.json"; ip = data_run / "cache/index.json"
    check(digest(mp) == plan["manifest_sha256"] == ref["plan"]["manifest_sha256"]
          and digest(ip) == plan["cache_index_sha256"] == ref["plan"]["cache_index_sha256"], "Data identity differs")
    data = {r["sample_id"]:r for r in json.loads(mp.read_text())["samples"]}; cached = {r["sample_id"]:r for r in json.loads(ip.read_text())["samples"]}
    ids = sorted(sid for sid,r in data.items() if r["eval_partition"] == "dev")
    check(len(ids) == 32 and plan["samples"] == ref["plan"]["samples"] and [r["sample_id"] for r in plan["samples"]] == ids, "Not exact fixed newdev32")
    new_modes = [candidate_mode + '__' + arm for arm in ARMS]
    origins = reference_origins(plan,ref,ref_audit,ids,check)
    lookup = {(r["sample_id"],r["mode"]):r for r in rows}
    check(len(origins) == 288 and len(lookup) == len(rows) == 384 and set(lookup) == set(origins) | {(sid,m) for sid in ids for m in new_modes}, "Wrong row coverage")
    raw_hashes = {}; input_hashes = {}; prior_hashes = {}
    for key, original in origins.items():
        row = lookup[key]
        check({k:v for k,v in row.items() if k not in MARKERS} == {k:v for k,v in original.items() if k not in MARKERS}, "Copied metric/metadata differs")
        check(row["measurement_origin"] == "copied_from_completed_paired_reference" and row["generation_timing_is_current_run"] is False
              and row["reference_provenance"] == plan["reference"], "Historical timing/reference marker missing")
    copied = {f"raw/{sid}__truth.npz" for sid in ids} | {r["raw_file"] for r in origins.values()}
    check({r["file"]:r["sha256"] for r in plan["reference_artifact_hashes"]} == {f:ref_audit["raw_artifact_sha256"][f] for f in copied}, "Copied inventory differs")
    for f in copied:
        checksum = ref_audit["raw_artifact_sha256"][f]
        check(digest(out / f) == digest(reference / f) == checksum, "Copied raw file changed")
        raw_hashes[f] = checksum
    inputs = json.loads((out / "input-files.json").read_text()); priors = json.loads((out / "prior-encodings.json").read_text())
    check(inputs == result["input_files"] and priors == result["prior_encodings"], "Input index/results disagree")
    inp = {r["sample_id"]:r for r in inputs}; enc = {r["sample_id"]:r for r in priors}
    ref_inp = {r["sample_id"]:r for r in ref["input_files"]}; ref_enc = {r["sample_id"]:r for r in ref["prior_encodings"]}
    check(len(inputs) == len(priors) == 32 and set(inp) == set(enc) == set(ids), "Input/prior coverage differs")
    samples = {}; observed_meta = {}; inv = {"data_rows": data, "cache_rows": cached}
    for sid in ids:
        d, c = data[sid], cached[sid]
        check(d["eval_partition"] == c["partition"] == "dev" and d["split"] == "val", "Nondev source")
        check(digest(mp.parent / d["file"]) == d["sha256"] and digest(ip.parent / c["file"]) == c["sha256"], "Source/cache changed")
        s = torch.load(ip.parent / c["file"], map_location="cpu", weights_only=True); samples[sid] = s
        times = s["history_timestamp_s"].numpy(); can = s["history_speed_timestamp_s"].numpy(); speeds = s["history_speed_mps"].numpy(); cutoff = float(s["cutoff_timestamp_s"])
        check(times.shape == can.shape == speeds.shape == (4,) and all(np.isfinite(x).all() for x in (times,can,speeds)), "Invalid observed history")
        check(np.all(np.diff(times)>0) and np.all(np.diff(can)>=0) and np.all(times <= cutoff+1e-6)
              and abs(times[-1]-cutoff)<=1e-6 and np.all(times-can>=-1e-6) and np.all(times-can<=.1+1e-6), "Future/stale input timestamp")
        check(tuple(s["uve_features"].shape) == (4,384,16,28) and torch.isfinite(s["uve_features"]).all().item(), "Invalid observed UVE")
        observed_meta[sid] = sample_provenance(s, inv)
        check(observed_meta[sid] == plan["samples"][ids.index(sid)], "Observed provenance differs")
    donors = {}
    for sid in ids:
        eligible = sorted(t for t in ids if data[t]["route"] != data[sid]["route"])
        different_day = [t for t in eligible if data[t]["recording_day"] != data[sid]["recording_day"]]
        if different_day: eligible = different_day
        donors[sid] = eligible[int.from_bytes(hashlib.sha256(f"17\0{sid}".encode()).digest()[:8], 'big') % len(eligible)]
    check(donors == plan["donors"], "Deterministic different-route donor mapping differs")
    torch.set_num_threads(4); metric, identity = load_metric(ROOT / ".deps/miniworld")
    check(identity == result["metric"] == ref["metric"], "Metric identity differs")
    metric_errors = {m:0. for m in METRICS}; rescored = []; interventions = []
    for number, sid in enumerate(ids, 1):
        s = samples[sid]; donor = donors[sid]; record = inp[sid]; p_record = enc[sid]
        check(record["donor"] == observed_meta[donor] and data[donor]["route"] != data[sid]["route"], "Donor provenance/route differs")
        check(digest(out / record["file"]) == record["sha256"] and record["reference_input_sha256"] == ref_inp[sid]["sha256"], "Input file binding differs")
        check(digest(reference / ref_inp[sid]["file"]) == ref_inp[sid]["sha256"] == ref_audit["input_artifact_sha256"][ref_inp[sid]["file"]], "Reference input changed")
        actual = read_npz(out / record["file"]); old = read_npz(reference / ref_inp[sid]["file"])
        check(set(actual) == {"correct_condition", "zero_uve_condition", "wrong_uve_condition", "zero_motion_condition", "gaussian_noise", "initial_latent", "observed_rgb"}, "Unexpected input fields")
        for key in ("gaussian_noise","initial_latent","observed_rgb"):
            check(np.array_equal(actual[key], old[key]), "Recipient seed/noise/RGB changed")
        noise, seed, rgb = (actual[k] for k in ("gaussian_noise","initial_latent","observed_rgb"))
        check(noise.dtype == seed.dtype == np.float32 and noise.shape == (1,48,3,16,28) and seed.shape == (1,48,1,16,28)
              and rgb.dtype == np.uint8 and np.array_equal(seed,s["initial_latent"].numpy()) and np.array_equal(rgb,s["rgb"][0].numpy()), "Seed/current image not independent observation")
        cond = {arm:actual[arm+"_condition"] for arm in ("correct",*ARMS)}; c,z,w,m = (cond[k] for k in ("correct",*ARMS))
        check(all(v.dtype == np.float32 and v.shape == (1,3,1105,16,28) and np.isfinite(v).all() for v in cond.values()), "Condition dtype/shape/finite differs")
        check(np.array_equal(c,old["condition"]), "Correct condition differs from actual reference")
        check(np.array_equal(c[:,:,:720],z[:,:,:720]) and np.array_equal(c[:,:,:720],w[:,:,:720]), "UVE intervention changed recipient pose")
        check(np.count_nonzero(z[:,:,720:]) == 0 and np.all(c[:,:,1104:]==1) and np.array_equal(c[:,:,1104:],w[:,:,1104:]), "Zero/wrong validity contract differs")
        own_features = s["uve_features"][-1:].numpy()[None]; other_features = samples[donor]["uve_features"][-1:].numpy()[None]
        check(np.array_equal(c[:,:,720:1104], np.repeat(own_features,3,axis=1))
              and np.array_equal(w[:,:,720:1104],np.repeat(other_features,3,axis=1)), "UVE is not the last causal recipient/donor feature")
        check(np.array_equal(c[:,:,720:],m[:,:,720:]) and np.array_equal(c[:,:1,:720],m[:,:1,:720])
              and np.array_equal(m[:,:,:720],np.repeat(m[:,:1,:720],3,axis=1)), "Zero motion changes non-pose inputs or is not static at current pose")
        changes = {"wrong_uve_feature_max_abs_difference":float(np.max(np.abs(c[:,:,720:1104]-w[:,:,720:1104]))),
            "zero_motion_pose_max_abs_difference":float(np.max(np.abs(c[:,:,:720]-m[:,:,:720]))), "other_controlled_channels_exact":True}
        check(changes == record["condition_checks"], "Logged intervention amplitudes differ")
        check(digest(out / p_record["file"]) == p_record["sha256"] == ref_enc[sid]["prior_file_sha256"]
              == ref_audit["prior_artifact_sha256"][ref_enc[sid]["prior_file"]], "Prior bytes differ from audited correct reference")
        prior = read_npz(out / p_record["file"])["static_prior"]
        check(prior.dtype == np.float32 and prior.shape == noise.shape and np.isfinite(prior).all(), "Prior contract differs")
        seed_error = float(np.max(np.abs(prior[:,:,:1]-seed)))
        check(seed_error == p_record["prior_seed_max_abs_error"] and seed_error <= .02 and p_record["repeated_raw_frames"] == 9
              and p_record["observed_rgb_sha256"] == arrsha(rgb), "Prior/current image provenance differs")
        mixed = .5*prior + .5*noise
        immutable = {"noise_sha256":arrsha(noise), "observed_seed_sha256":arrsha(seed), "prior_sha256":arrsha(prior),
            "mixed_initialization_sha256_before_seed_clamp":arrsha(mixed), "noise_seed":sample_seed(sid,17)}
        mixed[:,:,:1] = seed; immutable["mixed_initialization_sha256_after_seed_clamp"] = arrsha(mixed)
        correct_row = origins[sid,candidate_mode]
        check(all(correct_row[k] == value for k,value in immutable.items()), "Immutable inputs differ from correct reference")
        truth = read_npz(out / f"raw/{sid}__truth.npz")["truth"]
        check(np.array_equal(truth,s["rgb"].numpy()), "Scoring truth differs")
        for arm, mode in zip(ARMS,new_modes):
            row = lookup[sid,mode]; hashes = {**immutable, **condition_hashes(cond[arm])}
            check(all(row[k] == value for k,value in hashes.items()) and row["condition_shape"] == list(cond[arm].shape)
                  and row["condition_dtype"] == "torch.float32", "Arm tensor hashes differ")
            check(row["donor"] == (observed_meta[donor] if arm=="wrong_uve" else None), "Wrong arm donor metadata")
            meta = row["condition_metadata"]; speed = observed_meta[sid]["causal_speed"]
            check(all(meta[k] == value for k,value in speed.items()), "Recipient speed changed")
            check(meta["units_per_meter"] == (0. if arm=="zero_motion" else .01) and meta["query_offsets_s"] == [i/10 for i in range(9)]
                  and meta["feature_mode"] == {"zero_uve":"zero","wrong_uve":"wrong","zero_motion":"correct"}[arm], "Intervention semantics differs")
            check((row["sampling_steps"],row["cfg"],row["start_noise_time"],row["vae_dtype"],row["candidate_sha256"])
                  == (8,1.,.5,"float32",plan["candidate"]["sha256"]), "Candidate/sampler changed")
            check(row["input_file_sha256"] == record["sha256"] and row["prior_file_sha256"] == p_record["sha256"], "Arm actual-input file binding differs")
            check(row["measurement_origin"] == "new_warm_bridge_ablation" and row["generation_timing_is_current_run"] is True, "New timing origin missing")
            costs = [row[k] for k in ("generation_seconds","condition_seconds","prior_encode_seconds")]
            check(all(np.isfinite(v) and v>=0 for v in costs) and abs(sum(costs)-row["standalone_inference_seconds_including_prior_encode"])<1e-9, "Prior/condition cost missing")
            check(digest(out / row["raw_file"]) == row["raw_sha256"], "Prediction bytes changed")
            raw = read_npz(out / row["raw_file"])
            check(set(raw)=={"prediction","latents"} and raw["prediction"].dtype == np.uint8 and raw["prediction"].shape==truth.shape
                  and raw["latents"].dtype==np.float32 and raw["latents"].shape==prior.shape and np.isfinite(raw["latents"]).all()
                  and np.array_equal(raw["latents"][:,:,:1],seed), "Output shape/type/seed differs")
            scores = score_prediction(metric,raw["prediction"],truth)
            check(scores["evaluated_frame_indices"] == row["evaluated_frame_indices"] == list(range(1,9)), "Observed frame entered metrics")
            for name in METRICS:
                error = max(abs(scores[name]-row[name]),float(np.max(np.abs(np.array(scores[name+"_per_frame"])-row[name+"_per_frame"]))))
                metric_errors[name] = max(metric_errors[name],error)
                check(error <= (2e-6 if name=="lpips" else 1e-10), "RGB metric recomputation differs")
            rescored.append({"sample_id":sid,"route":row["route"],"mode":mode,**scores}); raw_hashes[row["raw_file"]] = row["raw_sha256"]
        input_hashes[record["file"]] = record["sha256"]; prior_hashes[p_record["file"]] = p_record["sha256"]
        interventions.append({"sample_id":sid,"donor_id":donor,**changes})
        if number%4==0: print(json.dumps({"audited_windows":number,"new_rows":3*number,"max_metric_error":metric_errors}),flush=True)
    scores = {(r["sample_id"],r["mode"]):r for r in rescored}; all_rows = [scores.get((r["sample_id"],r["mode"]),r) for r in rows]
    routes = sorted({data[sid]["route"] for sid in ids}); modes = sorted({r["mode"] for r in rows})
    check(len(routes)==4 and all(sum(data[sid]["route"]==r for sid in ids)==8 for r in routes), "Not four equal eight-window routes")
    means = {m:{route:{key:float(np.mean([r[key] for r in all_rows if r["mode"]==m and r["route"]==route])) for key in METRICS} for route in routes} for m in modes}
    summary = {m:{k:float(np.mean([means[m][r][k] for r in routes])) for k in METRICS} for m in modes}
    compare_tree(means,result["per_route"],check); compare_tree(summary,result["summary"],check)
    def compare(a,b):
        answer = {}
        for key in METRICS:
            delta = np.array([means[a][r][key]-means[b][r][key] for r in routes]); draws = np.random.default_rng(17).integers(0,4,(10000,4))
            answer[key] = {"route_equal_mean":float(delta.mean()), "route_bootstrap_95pct":np.quantile(delta[draws].mean(1),[.025,.975]).tolist(),
                "routes":4,"bootstrap_replicates":10000,"bootstrap_seed":17,"resampling_unit":"complete route mean","estimator":"equal weight per route",
                "positive_routes":int((delta>0).sum()),"negative_routes":int((delta<0).sum()),"zero_routes":int((delta==0).sum()),
                "per_route":dict(zip(routes,delta.tolist()))}
        return answer
    paired = {m:compare(m,candidate_mode) for m in new_modes}; compare_tree(paired,result["ablation_minus_correct"],check)
    gate = {}
    for m in (candidate_mode,*new_modes):
        comparisons = {b:compare(m,b) for b in BASELINES}
        passes = {b:comparisons[b]["lpips"]["route_bootstrap_95pct"][1]<0 and comparisons[b]["ssim"]["route_bootstrap_95pct"][0]>0 for b in BASELINES}
        gate[m] = {"comparisons":comparisons,"baseline_passed":passes,"all_three_baselines_passed_on_dev":all(passes.values())}
    compare_tree(gate,result["development_quality_gate"],check)
    timing = {m:{k:{"p50":float(np.median([r[k] for r in rows if r["mode"]==m])),"p95":float(np.percentile([r[k] for r in rows if r["mode"]==m],95)),"max":max(r[k] for r in rows if r["mode"]==m)} for k in
        ("generation_seconds","prior_encode_seconds","condition_seconds","standalone_inference_seconds_including_prior_encode")} for m in new_modes}
    compare_tree(timing,result["timing_seconds"],check)
    check(not torch.cuda.is_initialized(), "CPU audit initialized CUDA")
    report = {"schema":"miniworld-image-strong-ablations-audit-v1","status":"passed","checks":check.count,"completed_utc":datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds":time.monotonic()-began,"windows":32,"rows":384,"new_metric_rows_recomputed":96,"future_frames_recomputed":768,
        "copied_rows_exact":288,"historical_weak_rows_copied":0,"reference_supplemental_weak_rows":32,"byte_identical_copied_rgb_files":320,"actual_input_files_verified":32,"metric_max_absolute_error":metric_errors,
        "reference_audit":{"path":str(reference/"audit.json"),"sha256":digest(reference/"audit.json")},"training_audit_bindings":training,
        "all_mixed_initialization_hashes_recomputed":True,"recipient_seed_prior_noise_unchanged":True,"interventions_verified":interventions,
        "ablation_minus_correct_recomputed":paired,"development_quality_gate_recomputed":gate,"summary_recomputed":summary,"new_recomputed_rows":rescored,
        "source_sha256":{**{key:digest(out/filename) for key,filename in (("plan","plan.json"),("results","results.json"),("rows","rows.jsonl"),("inputs","input-files.json"),("prior_encodings","prior-encodings.json"))},
            "manifest":digest(mp),"cache_index":digest(ip),"audit_code":digest(Path(__file__)),"audit_common":digest(Path(__file__).with_name("audit_miniworld_lora_common.py")),
            "raw_reader":digest(Path(__file__).with_name("audit_miniworld_prior_bridge_evaluation.py")),"training_binding_helper":digest(Path(__file__).with_name("audit_miniworld_image_strong_evaluation.py"))},
        "raw_artifact_sha256":raw_hashes,"input_artifact_sha256":input_hashes,"prior_artifact_sha256":prior_hashes,
        "gpu_used":False,"cuda_initialized":False,"test_images_or_predictions_read":False,"overall_passed":False,
        "limitations":"Four development routes only. Saved CUDA inputs checked directly; no Gaussian/VAE/DiT regeneration. Zero-motion ray tensor repeats the actual current pose, without CPU/CUDA trig-equivalence claim. Donor is deliberate cross-route input corruption, causal relative to its own cutoff. Sensitivity does not establish the learned mechanism or a shared encoder-to-driving integration. Current/correct timings are historical, not paired speed measurement."}
    save_json(out/"audit.json",report)
    print(json.dumps({k:report[k] for k in ("status","checks","elapsed_seconds","metric_max_absolute_error")}),flush=True)
    return report


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",required=True,type=Path);audit(p.parse_args().out)
