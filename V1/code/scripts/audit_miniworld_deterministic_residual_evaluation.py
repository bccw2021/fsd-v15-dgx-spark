"""Independent CPU audit of deterministic residual2048 newdev32 outputs.

Recomputes32x8 pixel metrics and route bootstrap; verifies320 historical rows,
actual observation-only inputs, independent seed/current prior, final training
audit and original-FP32 decode timing records. No CUDA/model regeneration/test.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import time
import numpy as np
import torch

from audit_miniworld_lora_common import ROOT,Checks,digest,resolve,code_hashes
from audit_miniworld_prior_bridge_evaluation import arrsha,read_npz,MARKERS
from audit_miniworld_image_strong_evaluation import bind_training_audits
from evaluate_miniworld_lora_ablations import sample_provenance
from evaluate_miniworld_expanded import score_prediction
from evaluate_miniworld_prior_bridge import WARM_MODES
from measure_miniworld_perceptual import load_metric,save_json

MODE="deterministic_residual2048_t0.5"
STRONG="image_strong2048_rho0.5"
BRIDGE="bridge2048_rho0.5"
MAIN=(*WARM_MODES,BRIDGE,STRONG)
BASELINES=("repeat_current","incumbent","frozen_base")
METRICS=("lpips","ssim","psnr_db")
TIMINGS=("generation_seconds","model_seconds","decode_seconds","condition_seconds","prior_encode_seconds",
    "standalone_inference_seconds_including_prior_encode","first_four_future_ready_seconds","second_four_future_interval_seconds")
OBSERVED_KEYS={"condition","initial_latent","observed_rgb"}


def compare_tree(actual,expected,check):
    if isinstance(actual,dict):
        check(isinstance(expected,dict) and actual.keys()==expected.keys(),"Summary keys differ")
        for key in actual:compare_tree(actual[key],expected[key],check)
    elif isinstance(actual,list):
        check(isinstance(expected,list) and len(actual)==len(expected),"Summary list differs")
        for a,b in zip(actual,expected):compare_tree(a,b,check)
    elif isinstance(actual,float):check(np.isfinite(actual) and abs(actual-expected)<2e-6,"Recomputed summary differs")
    else:check(actual==expected,"Summary metadata differs")


def input_hashes(actual,prior):
    c=actual["condition"]
    return {"condition_sha256":arrsha(c),"pose_sha256":arrsha(c[:,:,:720]),
        "uve_sha256":arrsha(c[:,:,720:1104]),"validity_sha256":arrsha(c[:,:,1104:]),
        "observed_seed_sha256":arrsha(actual["initial_latent"]),"prior_sha256":arrsha(prior)}


def validate_observations(actual,old,prior,old_prior,sample,check):
    check(set(actual)==OBSERVED_KEYS,"Residual actual inputs must exclude Gaussian and future labels")
    check(set(old)==OBSERVED_KEYS|{"gaussian_noise"},"Audited strong observation fields differ")
    check(all(np.array_equal(actual[k],old[k]) for k in OBSERVED_KEYS),"Residual changed shared observations")
    c,seed,rgb=(actual[k] for k in ("condition","initial_latent","observed_rgb"))
    check(c.dtype==seed.dtype==prior.dtype==np.float32 and c.shape==(1,3,1105,16,28)
        and seed.shape==(1,48,1,16,28) and prior.shape==(1,48,3,16,28)
        and all(np.isfinite(a).all() for a in (c,seed,prior)),"Input/P precision, shape or finite contract differs")
    check(rgb.dtype==np.uint8 and rgb.shape==(256,448,3) and np.array_equal(rgb,sample["rgb"][0].numpy())
        and np.array_equal(seed,sample["initial_latent"].numpy()),"Observed RGB/independent seed differs")
    check(np.array_equal(prior,old_prior),"Static prior differs from independent audited current-only prior")
    latest=sample["uve_features"][-1:].numpy()[None]
    check(np.array_equal(c[:,:,720:1104],np.repeat(latest,3,axis=1)) and np.all(c[:,:,1104:]==1),"Condition must repeat latest observed UVE with validity1")
    return input_hashes(actual,prior)


def validate_timing(row,check):
    check(all(np.isfinite(row[k]) and row[k]>=0 for k in TIMINGS),"Invalid timing values")
    chunks=row["decode_chunk_seconds"]
    check(len(chunks)==2 and all(np.isfinite(x) and x>=0 for x in chunks),"Two FP32 decode groups required")
    elapsed=row["generation_seconds"];first=row["first_four_future_ready_seconds"]
    full=row["full_eight_future_ready_seconds"];second=row["second_four_future_interval_seconds"]
    check(0<=row["model_seconds"]<=first<=full<=elapsed
        and row["model_seconds"]+sum(chunks)<=elapsed+1e-9,"Decode readiness cannot precede both DiT calls")
    relations={"decode_seconds":sum(chunks),"second_four_future_interval_seconds":full-first,
        "standalone_inference_seconds_including_prior_encode":elapsed+row["condition_seconds"]+row["prior_encode_seconds"]}
    check(all(np.isfinite(row[k]) and abs(row[k]-v)<1e-9 for k,v in relations.items()),"Decode/prior/condition accounting differs")
    check(first>=row["model_seconds"]+chunks[0]-1e-9 and second>=chunks[1]-1e-9,"Chunk decode exceeds available time")
    check(row["timing_schedule"]=="Both full-prefix DiT forwards finish before streaming VAE2+1 decode; first-ready includes both forwards",
        "Incorrect first-ready scope")
    check(isinstance(row["peak_cuda_allocated_bytes"],int) and row["peak_cuda_allocated_bytes"]>0,"Actual GPU memory evidence missing")


def validate_new_row(row,hashes,provenance,record,prior_record,check):
    check((row["prediction_kind"],row["time"],row["current_slot"],row["model_forward_calls"],row["generated_prefix_latents"])
        ==("deterministic_static_prior_residual",.5,2,2,1),"Residual prediction contract differs")
    check(row["generated_prefix_detached"] is True and row["teacher_prefix"] is False and row["gaussian_noise_used"] is False,
        "Residual must use its own detached generated prefix without Gaussian")
    check(not any(k in row for k in ("noise_seed","noise_sha256","mixed_initialization_sha256_before_seed_clamp","mixed_initialization_sha256_after_seed_clamp")),
        "Residual row falsely claims Gaussian/mixed initialization")
    check(row["seed_source"]=="independent observed latent; static-prior slot0 ignored"
        and (row["vae_dtype"],row["sampling_steps"],row["cfg"])==("float32",None,1.),"Independent seed or FP32 deterministic precision changed")
    check(all(row[k]==v for k,v in hashes.items()) and row["condition_shape"]==[1,3,1105,16,28]
        and row["condition_dtype"]=="torch.float32","Actual input hashes differ")
    meta=row["condition_metadata"]
    check(all(meta[k]==v for k,v in provenance["causal_speed"].items()) and meta["units_per_meter"]==.01
        and meta["query_offsets_s"]==[i/10 for i in range(9)] and meta["feature_mode"]=="correct","Observed CAN condition differs")
    check(record["gaussian_noise_used"] is False and row["input_file_sha256"]==record["sha256"]
        and row["prior_file_sha256"]==prior_record["sha256"] and row["prior_encode_seconds"]==prior_record["prior_encode_seconds"],
        "Input/P binding or full prior cost differs")
    validate_timing(row,check)


def recompute_summary(rows,ids,data,check):
    routes=sorted({data[sid]["route"] for sid in ids});modes=(*MAIN,MODE)
    check(len(routes)==4 and all(sum(data[sid]["route"]==r for sid in ids)==8 for r in routes),"Require four eight-window routes")
    pairs={(r["sample_id"],r["mode"]) for r in rows}
    check(len(rows)==len(pairs)==352 and pairs=={(sid,m) for sid in ids for m in modes},"Require historical320 plus new32, no weak supplement")
    per_route={m:{route:{k:float(np.mean([r[k] for r in rows if r["mode"]==m and r["route"]==route])) for k in METRICS} for route in routes} for m in modes}
    summary={m:{k:float(np.mean([per_route[m][r][k] for r in routes])) for k in METRICS} for m in modes}
    def compare(base):
        result={}
        for metric in METRICS:
            delta=np.array([per_route[MODE][r][metric]-per_route[base][r][metric] for r in routes])
            draws=np.random.default_rng(17).integers(0,4,(10000,4))
            result[metric]={"route_equal_mean":float(delta.mean()),"route_bootstrap_95pct":np.quantile(delta[draws].mean(1),[.025,.975]).tolist(),
                "routes":4,"bootstrap_replicates":10000,"bootstrap_seed":17,"resampling_unit":"complete route mean","estimator":"equal weight per route",
                "positive_routes":int((delta>0).sum()),"negative_routes":int((delta<0).sum()),"zero_routes":int((delta==0).sum()),"per_route":dict(zip(routes,delta.tolist()))}
        return result
    comparisons={b:compare(b) for b in (*BASELINES,STRONG,BRIDGE)}
    passed={b:comparisons[b]["lpips"]["route_bootstrap_95pct"][1]<0 and comparisons[b]["ssim"]["route_bootstrap_95pct"][0]>0 for b in BASELINES}
    new=[r for r in rows if r["mode"]==MODE]
    timing={k:{"p50":float(np.median([r[k] for r in new])),"p95":float(np.percentile([r[k] for r in new],95)),"max":float(max(r[k] for r in new))} for k in TIMINGS}
    return {"summary":summary,"per_route":per_route,"candidate_minus_comparisons":comparisons,
        "development_quality_gate":{"baseline_passed":passed,"all_three_baselines_passed_on_dev":all(passed.values())},"timing_seconds":timing}


def bind_residual_training(plan,reference_plan,data_run,check):
    candidate=plan["candidate"];run=resolve(candidate["path"]).parent.parent
    check(run==data_run/"deterministic-residual" and candidate["step"]==2048,"Wrong formal residual run/checkpoint")
    path=run/"training-audit-1024-2048.json";audit=json.loads(path.read_text())
    check(plan["training_audit"]=={"path":str(path),"sha256":digest(path),"schema":"miniworld-deterministic-residual-training-audit-v1"},"Training audit binding differs")
    check((audit["schema"],audit["status"],audit["global_start_step"],audit["global_end_step"],audit["new_updates"])
        ==("miniworld-deterministic-residual-training-audit-v1","passed",1024,2048,1024),"Completed independent training audit required")
    check(resolve(audit["run"])==run and digest(resolve(candidate["path"]))==candidate["sha256"]==audit["checkpoint_sha256"],"Formal checkpoint changed")
    check(plan["parent"]==reference_plan["training_provenance"]["parent"]
        and digest(resolve(plan["parent"]["path"]))==plan["parent"]["sha256"]==audit["parent_checkpoint_sha256"],"Residual/strong parent B1024 differs")
    config=json.loads((run/"experiment-plan.json").read_text())["config"];parent=resolve(plan["parent"]["path"])
    check(config["schema"]=="miniworld-deterministic-residual-training-v1" and config["loss_kind"]=="deterministic_static_prior_residual"
        and config["residual"]["time"]==.5 and config["residual"]["rgb_weight"]==.5 and config["residual"]["perceptual_weight"]==1.
        and config["experiment_selection"]["status"]=="ready","Bound training objective/selection differs")
    code_hashes(config["code_sha256"],check)
    files={"plan":run/"experiment-plan.json","log":run/"training/steps-1024-2048.jsonl","report":run/"training/report-1024-2048.json",
        "initialization":run/"training/initialization.pt","init_identity":run/"training/initialization-identity.json",
        "checkpoint":resolve(candidate["path"]),"parent_checkpoint":parent,"control_checkpoint":parent.parent/"checkpoint-2048.pt",
        "control_log":parent.parent/"steps-1024-2048.jsonl","manifest":data_run/"data/manifest.json","cache_index":data_run/"cache/index.json",
        "prior_audit":resolve(config["static_prior_cache"]["directory"])/"audit.json",
        "selection_decision":data_run/"deterministic-residual-decision.json",
        "preflight_plan":data_run/"deterministic-residual-preflight/plan.json","preflight_results":data_run/"deterministic-residual-preflight/results.json",
        "preflight_initialization":data_run/"deterministic-residual-preflight/initialization.json",
        "audit_code":ROOT/"scripts/audit_miniworld_deterministic_residual_training.py",
        "audit_common":ROOT/"scripts/audit_miniworld_lora_common.py","state_audit_helper":ROOT/"scripts/audit_miniworld_image_strong_training.py"}
    check(all(audit["source_sha256"][key]==digest(value) for key,value in files.items()),"Training audit sources changed")
    identity=json.loads(files["init_identity"].read_text())
    check(identity=={"actual_equals_parent":True,"state_sha256":plan["initial_component_sha256"]},"Complete inherited initialization identity differs")
    check(all(audit[key] is True for key in ("parent_and_initial_UVE_LoRA_Adam_RNG_exact","final_global_RNG_unchanged_from_initial",
        "sample_and_task_identical_to_control","generated_prefix_records_and_preflight_verified","active_future_labels_verified"))
        and all(audit[key] is False for key in ("gaussian_and_time_draws_used","gpu_used","cuda_initialized","test_images_or_predictions_read")),"Training audit deterministic contract differs")
    return {"path":str(path),"sha256":digest(path),"checkpoint_sha256":candidate["sha256"],"parent_checkpoint_sha256":plan["parent"]["sha256"]}


def audit(out,*,metadata_only=False):
    began=time.monotonic();check=Checks();out=resolve(out)
    required=("plan.json","results.json","rows.jsonl","progress.json","input-files.json","prior-encodings.json")
    missing=[name for name in required if not (out/name).is_file()]
    if metadata_only:
        result={"status":"pending_evaluation" if missing else "ready_for_cpu_audit","missing":missing,"cuda_initialized":torch.cuda.is_initialized(),"audit_written":False}
        check(not result["cuda_initialized"],"CPU metadata initialized CUDA");print(json.dumps(result),flush=True);return result
    if missing:raise FileNotFoundError("Completed residual evaluation required: "+str(missing))
    if (out/"audit.json").exists():raise FileExistsError("Preserve existing audit evidence")
    check(not torch.cuda.is_initialized(),"CPU audit must not initialize CUDA")
    plan=json.loads((out/"plan.json").read_text());result=json.loads((out/"results.json").read_text())
    rows=[json.loads(line) for line in (out/"rows.jsonl").read_text().splitlines() if line.strip()]
    check(result["plan"]==plan and result["rows"]==rows,"Plan/results/log differ")
    check(json.loads((out/"progress.json").read_text())=={"stage":"complete","rows":352,"reused_rows":320,"new_rows":32},"Incomplete evaluation")
    check((plan["schema"],plan["cohort"],plan["mode"],plan["metric_frames"],plan["bootstrap_draws"],plan["bootstrap_seed"],plan["reused_rows"],plan["new_rows"],plan["historical_weak_rows_copied"])
        ==("miniworld-deterministic-residual-development-v1","newdev32",MODE,list(range(1,9)),10000,17,320,32,0),"Wrong fixed evaluation matrix")
    check((plan["time"],plan["model_forward_calls"],plan["gaussian_noise_used"],plan["teacher_prefix"],plan["cfg"],plan["vae_dtype"],plan["scale"])
        ==(.5,2,False,False,1.,"float32",.01),"Residual inference control differs")
    check(result["overall_passed"] is False and result["test_evaluated"] is False and result["selection_is_final_test_authorization"] is False,"Development cannot pass/release test")
    from evaluate_miniworld_deterministic_residual import SOURCES
    check(set(plan["code_sha256"])==set(SOURCES),"Evaluation source inventory changed");code_hashes(plan["code_sha256"],check)
    reference=resolve(plan["reference"]["directory"]);data_run=reference.parent
    check(reference==data_run/"image-strong-evaluation-2048","Wrong reference run")
    for name in (*required,"audit.json"):
        check(digest(reference/name)==plan["reference"][name.replace(".","_")+"_sha256"],"Strong reference artifact changed")
    old=json.loads((reference/"results.json").read_text());old_audit=json.loads((reference/"audit.json").read_text())
    check((old_audit["schema"],old_audit["status"],old_audit["rows"],old_audit["windows"],old_audit["historical_weak_rows"])
        ==("miniworld-image-strong-development-audit-v1","passed",320,32,32),"Independent strong audit required")
    for key,name in (("plan","plan.json"),("results","results.json"),("rows","rows.jsonl"),("inputs","input-files.json"),("prior_encodings","prior-encodings.json")):
        check(old_audit["source_sha256"][key]==digest(reference/name),"Strong audit/source binding changed")
    check(old_audit["source_sha256"]["audit_code"]==digest(ROOT/"scripts/audit_miniworld_image_strong_evaluation.py")
        and old_audit["source_sha256"]["audit_common"]==digest(ROOT/"scripts/audit_miniworld_lora_common.py"),"Strong audit code changed")
    strong_training=bind_training_audits(old["plan"],check)
    check(strong_training==old_audit["training_audit_bindings"],"Strong training audit binding changed")
    training=bind_residual_training(plan,old["plan"],data_run,check)
    mp=data_run/"data/manifest.json";ip=data_run/"cache/index.json"
    check(digest(mp)==plan["manifest_sha256"]==old["plan"]["manifest_sha256"]
        and digest(ip)==plan["cache_index_sha256"]==old["plan"]["cache_index_sha256"],"Data source identity differs")
    data={r["sample_id"]:r for r in json.loads(mp.read_text())["samples"]};cached={r["sample_id"]:r for r in json.loads(ip.read_text())["samples"]}
    ids=sorted(sid for sid,r in data.items() if r["eval_partition"]=="dev")
    check(len(ids)==32 and [r["sample_id"] for r in plan["samples"]]==ids and plan["samples"]==old["plan"]["samples"],"Not the fixed newdev32")
    origins={(r["sample_id"],r["mode"]):r for r in old["rows"]};lookup={(r["sample_id"],r["mode"]):r for r in rows}
    check(len(old["rows"])==len(origins)==320 and set(origins)=={(sid,m) for sid in ids for m in MAIN},"Strong main320 contaminated/incomplete")
    weak=old["historical_weak_rows"]
    check(len(weak)==32 and sorted(r["sample_id"] for r in weak)==ids and all(r["mode"]=="image_auxiliary2048_rho0.5" for r in weak),"Weak supplement boundary differs")
    check(len(rows)==len(lookup)==352 and set(lookup)==set(origins)|{(sid,MODE) for sid in ids},"Residual main352 contaminated/incomplete")
    check([(r["sample_id"],r["mode"]) for r in rows[:320]]==[(sid,m) for sid in ids for m in MAIN]
        and [r["sample_id"] for r in rows[320:]]==ids,"Declared row order differs")
    for key,origin in origins.items():
        row=lookup[key]
        check({k:v for k,v in row.items() if k not in MARKERS}=={k:v for k,v in origin.items() if k not in MARKERS},"Historical metric/metadata changed")
        check(row["measurement_origin"]=="copied_audited_strong_main_reference" and row["generation_timing_is_current_run"] is False
            and row["reference_provenance"]==plan["reference"],"Historical timing/provenance marker differs")
    copied={r["raw_file"] for r in origins.values()}|{f"raw/{sid}__truth.npz" for sid in ids}
    check({r["file"]:r["sha256"] for r in plan["reference_artifact_hashes"]}=={f:old_audit["raw_artifact_sha256"][f] for f in copied},"Copied raw inventory differs")
    raw_hashes={};input_hashes_out={};prior_hashes={}
    for name in copied:
        value=old_audit["raw_artifact_sha256"][name]
        check(digest(out/name)==digest(reference/name)==value,"Historical raw bytes changed");raw_hashes[name]=value
    inputs=json.loads((out/"input-files.json").read_text());priors=json.loads((out/"prior-encodings.json").read_text())
    check(inputs==result["input_files"] and priors==result["prior_encodings"],"Input/P indices disagree")
    inp={r["sample_id"]:r for r in inputs};enc={r["sample_id"]:r for r in priors}
    old_inp={r["sample_id"]:r for r in old["input_files"]};old_enc={r["sample_id"]:r for r in old["prior_encodings"]}
    check(len(inputs)==len(priors)==32 and set(inp)==set(enc)==set(ids),"Actual input/P coverage differs")
    previews=[min(sid for sid in ids if data[sid]["route"]==route) for route in sorted({data[sid]["route"] for sid in ids})]
    check(plan["preview_ids"]==old["plan"]["preview_ids"]==previews and len(previews)==4,"Fixed previews differ")
    torch.set_num_threads(4);metric,identity=load_metric(ROOT/".deps/miniworld")
    check(identity==result["metric"]==old["metric"],"Metric implementation/weights differ")
    errors={k:0. for k in METRICS};rescored=[]
    for number,sid in enumerate(ids,1):
        d,c=data[sid],cached[sid]
        check(d["eval_partition"]==c["partition"]=="dev" and d["split"]=="val","Nondev payload")
        check(digest(mp.parent/d["file"])==d["sha256"] and digest(ip.parent/c["file"])==c["sha256"],"Source/cache bytes changed")
        sample=torch.load(ip.parent/c["file"],map_location="cpu",weights_only=True)
        times=sample["history_timestamp_s"].numpy();can=sample["history_speed_timestamp_s"].numpy();speeds=sample["history_speed_mps"].numpy();cutoff=float(sample["cutoff_timestamp_s"])
        check(times.shape==can.shape==speeds.shape==(4,) and all(np.isfinite(x).all() for x in (times,can,speeds))
            and np.all(np.diff(times)>0) and np.all(np.diff(can)>=0) and np.all(times<=cutoff+1e-6) and abs(times[-1]-cutoff)<=1e-6
            and np.all(times-can>=-1e-6) and np.all(times-can<=.1+1e-6),"Future/stale observed history")
        check(tuple(sample["uve_features"].shape)==(4,384,16,28) and torch.isfinite(sample["uve_features"]).all().item(),"Invalid observed features")
        provenance=sample_provenance(sample,{"data_rows":data,"cache_rows":cached})
        check(provenance==plan["samples"][ids.index(sid)],"Source observation provenance differs")
        record,p_record=inp[sid],enc[sid]
        check(digest(out/record["file"])==record["sha256"] and record["reference_input_sha256"]==old_inp[sid]["sha256"],"Actual input file changed")
        check(digest(reference/old_inp[sid]["file"])==old_inp[sid]["sha256"]==old_audit["input_artifact_sha256"][old_inp[sid]["file"]],"Strong input file changed")
        check(digest(out/p_record["file"])==p_record["sha256"] and digest(reference/old_enc[sid]["prior_file"])
            ==old_enc[sid]["prior_file_sha256"]==old_audit["prior_artifact_sha256"][old_enc[sid]["prior_file"]],"Prior file binding differs")
        actual=read_npz(out/record["file"]);previous=read_npz(reference/old_inp[sid]["file"])
        prior_file=read_npz(out/p_record["file"]);old_prior_file=read_npz(reference/old_enc[sid]["prior_file"])
        check(set(prior_file)==set(old_prior_file)=={"static_prior"},"Unexpected prior fields")
        prior=prior_file["static_prior"];hashes=validate_observations(actual,previous,prior,old_prior_file["static_prior"],sample,check)
        check(all(origins[sid,STRONG][k]==v for k,v in hashes.items()),"Independent observation hashes differ from strong")
        error=float(np.max(np.abs(prior[:,:,:1]-actual["initial_latent"])))
        check(error==p_record["prior_seed_max_abs_error"] and error<=.02 and p_record["repeated_raw_frames"]==9
            and p_record["observed_rgb_sha256"]==arrsha(actual["observed_rgb"]),"Current-prior/seed provenance differs")
        truth=read_npz(out/f"raw/{sid}__truth.npz")["truth"]
        check(np.array_equal(truth,sample["rgb"].numpy()),"Scoring truth differs")
        row=lookup[sid,MODE]
        check(row["partition"]=="dev" and row["split"]=="val" and all(row[k]==d[k] for k in ("route","recording_day")),"New row cohort differs")
        check(row["candidate_sha256"]==plan["candidate"]["sha256"] and row["measurement_origin"]=="new_deterministic_residual"
            and row["generation_timing_is_current_run"] is True,"New weight/timing provenance differs")
        validate_new_row(row,hashes,provenance,record,p_record,check)
        check(digest(out/row["raw_file"])==row["raw_sha256"],"New prediction raw bytes differ")
        raw=read_npz(out/row["raw_file"])
        check(set(raw)=={"prediction","latents"} and raw["prediction"].dtype==np.uint8 and raw["prediction"].shape==(9,256,448,3)
            and raw["latents"].dtype==np.float32 and raw["latents"].shape==prior.shape and np.isfinite(raw["latents"]).all()
            and np.array_equal(raw["latents"][:,:,:1],actual["initial_latent"]),"Prediction shape/finite/independent seed differs")
        scores=score_prediction(metric,raw["prediction"],truth)
        check(scores["evaluated_frame_indices"]==row["evaluated_frame_indices"]==list(range(1,9)),"Observed frame entered metrics")
        for name in METRICS:
            value=max(abs(scores[name]-row[name]),float(np.max(np.abs(np.array(scores[name+"_per_frame"])-row[name+"_per_frame"]))))
            errors[name]=max(errors[name],value);check(value<=(2e-6 if name=="lpips" else 1e-10),"Recomputed pixel metric differs")
        rescored.append({**row,**scores});raw_hashes[row["raw_file"]]=row["raw_sha256"]
        input_hashes_out[record["file"]]=record["sha256"];prior_hashes[p_record["file"]]=p_record["sha256"]
        if number%4==0:print(json.dumps({"audited_windows":number,"new_rows":number,"max_metric_error":errors}),flush=True)
    recomputed=recompute_summary([*rows[:320],*rescored],ids,data,check)
    for key,value in recomputed.items():compare_tree(value,result[key],check)
    check(not torch.cuda.is_initialized(),"CPU audit initialized CUDA")
    report={"schema":"miniworld-deterministic-residual-development-audit-v1","status":"passed","checks":check.count,
        "completed_utc":datetime.now(timezone.utc).isoformat(),"elapsed_seconds":time.monotonic()-began,"windows":32,"rows":352,
        "new_metric_rows_recomputed":32,"future_frames_recomputed":256,"copied_rows_exact":320,"historical_weak_rows_copied":0,
        "byte_identical_copied_rgb_files":352,"actual_input_files_verified":32,"metric_max_absolute_error":errors,
        "training_audit_binding":training,"reference_training_audit_bindings":strong_training,
        "reference_audit":{"path":str(reference/"audit.json"),"sha256":digest(reference/"audit.json")},
        "gaussian_and_future_fields_absent_from_actual_inputs":True,"recipient_seed_prior_condition_unchanged":True,
        "deterministic_timing_checked_rows":32,"summary_recomputed":recomputed["summary"],
        "comparisons_recomputed":recomputed["candidate_minus_comparisons"],"development_quality_gate_recomputed":recomputed["development_quality_gate"],
        "source_sha256":{**{key:digest(out/name) for key,name in (("plan","plan.json"),("results","results.json"),("rows","rows.jsonl"),("inputs","input-files.json"),("prior_encodings","prior-encodings.json"),("progress","progress.json"))},
            "manifest":digest(mp),"cache_index":digest(ip),"audit_code":digest(Path(__file__)),"audit_common":digest(ROOT/"scripts/audit_miniworld_lora_common.py"),
            "raw_reader":digest(ROOT/"scripts/audit_miniworld_prior_bridge_evaluation.py"),"reference_training_helper":digest(ROOT/"scripts/audit_miniworld_image_strong_evaluation.py")},
        "raw_artifact_sha256":raw_hashes,"input_artifact_sha256":input_hashes_out,"prior_artifact_sha256":prior_hashes,
        "gpu_used":False,"cuda_initialized":False,"test_images_or_predictions_read":False,"overall_passed":False,
        "limitations":"CPU audit of saved tensors, bound inference source and training evidence; no DiT/VAE regeneration. Two-forward generated-prefix and FP32 decode semantics are checked through source/records, not an independent GPU trace. No Gaussian pairing or flow equivalence. Full condition/prior costs included; UVE and independent seed encode excluded. Two DiT calls finish before decode; decoder.begin overhead included. Historical320 timings are not concurrent speed controls. Four development routes, no independent-test or final latency pass."}
    save_json(out/"audit.json",report);print(json.dumps({k:report[k] for k in ("status","checks","elapsed_seconds","metric_max_absolute_error")}),flush=True);return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--metadata-only",action="store_true");args=parser.parse_args();audit(args.out,metadata_only=args.metadata_only)
