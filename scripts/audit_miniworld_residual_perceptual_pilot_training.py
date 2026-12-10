"""Independent CPU artifact audit of matched residual2048->2304 LPIPS pilots.

Each arm has256 fixed epoch2 updates. Audit complete parent initialization,
new logs/checkpoint/Adam/RNG, source-bound preflight, then optionally pair arms.
No model/gradient replay, GPU, test payloads or final-quality authorization.
"""
from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import torch

from audit_miniworld_lora_common import (Checks, digest, resolve, code_hashes,
    parameter_shapes, lora_contract, restore_cpu_rng, state_delta)
from audit_miniworld_image_strong_training import equal_tree, verify_optimizer
from prepare_miniworld_optimize_cache import atomic_json
from preflight_miniworld_deterministic_residual import state_digest
from train_miniworld_residual_perceptual_pilot import SOURCES as TRAIN_SOURCES

START, END = 2048, 2304
KIND = "deterministic_static_prior_residual"
RNG_KEYS = ("torch_rng_state", "cuda_rng_state", "python_rng_state", "numpy_rng_state")
STATE_KEYS = ("adapter", "lora", "optimizer", *RNG_KEYS)
ARMS = {"control": 1., "perceptual4": 4.}
SCHEMA = "miniworld-residual-perceptual-pilot-training-audit-v1"
AUDIT_FILE = "training-audit-2048-2304.json"
DIFFERENCES = {"schema", "arm", "loss", "code_sha256", "warm_start", "residual",
    "updates", "checkpoints", "continuation_global_step", "new_updates",
    "experiment_selection", "parent_training_audit", "pilot_preflight"}
REQUIRED = ("experiment-plan.json", "training/initialization.pt", "training/initialization-identity.json",
    "training/steps-2048-2304.jsonl", "training/checkpoint-2304.pt", "training/report-2048-2304.json", "progress.json")


def readiness(run):
    run = resolve(run)
    missing = [name for name in REQUIRED if not (run/name).is_file()]
    return {"status": "pending_training_artifacts" if missing else "ready_for_cpu_audit",
        "run": str(run), "missing": missing, "audit_passed": False,
        "cuda_initialized": torch.cuda.is_initialized(), "gpu_used": False,
        "experiment_selected_by_audit": False}


def verify_config(config, parent, check):
    arm = config["arm"]; check(arm in ARMS, "Unknown pilot arm")
    check((config["schema"],config["loss_kind"],config["continuation_global_step"],config["seed"],
        config["updates"],config["checkpoints"],config["new_updates"],config["windows"])
        == ("miniworld-residual-perceptual-pilot-training-v1",KIND,START,17,END,[END],256,1024), "Pilot interval/objective differs")
    check({k:v for k,v in config.items() if k not in DIFFERENCES}
        == {k:v for k,v in parent.items() if k not in DIFFERENCES}, "Inherited configuration drift")
    r = config["residual"]
    check({k:v for k,v in r.items() if k != "perceptual_weight"}
        == {k:v for k,v in parent["residual"].items() if k != "perceptual_weight"}, "Residual objective differs beyond LPIPS weight")
    check((r["time"],r["velocity_weight"],r["rgb_weight"],r["perceptual_weight"],r["prediction"],r["gaussian_noise_used"],r["teacher_prefix"])
        == (.5,1.,.5,ARMS[arm],"G=P+.5*v",False,False), "Wrong arm weights/causal objective")
    check(config["loss"] == f"MSE(v,2*(Y-P)) + .5 multiscale RGB Charbonnier + {ARMS[arm]} LPIPS-Squeeze", "Loss description differs")
    check(config["gradient_clip"] == 1. and config["task_policy"] == "alternating", "Clipping/tasks changed")
    check(set(config["code_sha256"]) == set(TRAIN_SOURCES), "Pilot source inventory differs")
    selection = config["experiment_selection"]
    check(selection["test_evaluated"] is False and selection["selection_is_final_test_authorization"] is False
        and selection["paired_arms"] == ARMS and selection["global_update_interval"] == [START,END]
        and "not preregistered" in selection["selection"], "Pilot selection disclosure differs")
    if "decision" in selection:
        check(digest(resolve(selection["decision"]["path"])) == selection["decision"]["sha256"], "Optional selection decision changed")


def verify_rows(rows, ids, data, arm, check):
    check(len(rows)==256 and len(ids)==1024 and len({r["sample_id"] for r in rows})==256, "Require256 unique epoch2 updates")
    order = np.random.default_rng(np.random.SeedSequence([17,2])).permutation(len(ids))
    for index,row in enumerate(rows):
        step=START+index;task=step%2;slot=task+1
        check((row["step"],row["sample_id"],row["context_tasks"],row["arm"])
            == (step+1,ids[int(order[index])],[task],arm), "Global epoch2 sample/task/arm order differs")
        check(data[row["sample_id"]]["eval_partition"]=="train", "Nontraining optimization sample")
        check(not {"noise_seed","s","rho","flow_loss"}&row.keys(), "Random flow fields in deterministic log")
        check((row["loss_kind"],row["prediction_kind"],row["time"],row["current_slot"],row["rgb_weight"],row["perceptual_weight"],row["raw_frame_indices"])
            == (KIND,KIND,.5,slot,.5,ARMS[arm],list(range(1+4*task,5+4*task))), "Active labels/objective changed")
        check(row["teacher_prefix"] is False and row["gaussian_noise_used"] is False
            and row["generated_prefix_detached"] is True and row["image_supervision_enabled"] is True, "Causal prefix policy changed")
        check((row["model_forward_calls"],row["generated_prefix_latents"])==(slot,task)
            and row["seed_source"]=="independent observed latent; static-prior slot0 ignored", "Generated prefix/seed differs")
        for key in ("loss","latent_velocity_loss","rgb_loss","perceptual_loss","image_loss_weighted","gradient_norm","elapsed_seconds"):
            check(np.isfinite(row[key]) and row[key]>=0, "Nonfinite/negative loss/norm/time")
        for key in ("generated_min","generated_max","decoded_min","decoded_max","decoded_saturated_fraction"):
            check(np.isfinite(row[key]), "Nonfinite endpoint/decode")
        check(row["generated_min"]<=row["generated_max"] and row["decoded_min"]<=row["decoded_max"]
            and 0<=row["decoded_saturated_fraction"]<=1, "Endpoint/decode bounds invalid")
        weighted=.5*row["rgb_loss"]+ARMS[arm]*row["perceptual_loss"]
        check(np.isclose(row["image_loss_weighted"],weighted,rtol=1e-5,atol=1e-6)
            and np.isclose(row["loss"],row["latent_velocity_loss"]+weighted,rtol=1e-5,atol=1e-6), "Pilot loss arithmetic differs")
        if index:check(row["elapsed_seconds"]>rows[index-1]["elapsed_seconds"], "Training time did not increase")


def source_bindings(run, data_run, config):
    pre=resolve(config["pilot_preflight"]["directory"])
    paths={"plan":run/"experiment-plan.json","log":run/"training/steps-2048-2304.jsonl",
        "report":run/"training/report-2048-2304.json","initialization":run/"training/initialization.pt",
        "init_identity":run/"training/initialization-identity.json","checkpoint":run/"training/checkpoint-2304.pt",
        "progress":run/"progress.json","parent_checkpoint":data_run/"deterministic-residual/training/checkpoint-2048.pt",
        "parent_audit":resolve(config["parent_training_audit"]["path"]),"manifest":data_run/"data/manifest.json",
        "cache_index":data_run/"cache/index.json","prior_audit":resolve(config["static_prior_cache"]["directory"])/"audit.json",
        "preflight_plan":pre/"plan.json","preflight_results":pre/"results.json","preflight_initialization":pre/"initialization.json",
        "audit_code":Path(__file__),"audit_common":Path(__file__).with_name("audit_miniworld_lora_common.py"),
        "state_audit_helper":Path(__file__).with_name("audit_miniworld_image_strong_training.py"),
        "parent_reader":Path(__file__).with_name("evaluate_miniworld_deterministic_residual.py")}
    if "decision" in config["experiment_selection"]:
        paths["selection_decision"]=resolve(config["experiment_selection"]["decision"]["path"])
    return paths


def bind_parent(config, data_run, inv, check):
    from evaluate_miniworld_deterministic_residual import read_candidate
    parent=read_candidate(data_run/"deterministic-residual",data_run,inv)
    check(config["parent_training_audit"]==parent["training_audit"], "Parent independent training audit changed")
    w=config["warm_start"]
    check(resolve(w["path"]).resolve()==resolve(parent["candidate"]["path"]).resolve()
        and w["sha256"]==parent["candidate"]["sha256"]
        and w["training_provenance"]==parent["candidate"]["training_provenance"]
        and w["parent_lora_configuration"]==parent["state"]["lora_configuration"], "Complete residual2048 parent chain differs")
    verify_config(config,parent["config"],check)
    return parent


def verify_trace_arrays(inputs, outputs, row, sample, prior, check):
    """Independently inspect actual saved train-only calls, without replay."""
    check(set(inputs)=={"observed_seed","static_prior","condition","observed_rgb"}, "Unexpected trace input/label fields")
    slot=row["current_slot"];seed=inputs["observed_seed"];p=inputs["static_prior"];c=inputs["condition"]
    check(slot in (1,2) and seed.shape==(1,48,1,16,28) and p.shape==(1,48,3,16,28)
        and c.shape==(1,3,1105,16,28), "Actual trace shapes differ")
    check(all(v.dtype==np.float32 and np.isfinite(v).all() for v in (seed,p,c)), "Actual trace precision/finite differs")
    check(np.array_equal(seed,sample["initial_latent"].numpy()) and np.array_equal(p,prior.numpy())
        and np.array_equal(inputs["observed_rgb"],sample["rgb"][0].numpy()), "Actual trace seed/currentRGB/P differ from bound train source")
    check(np.array_equal(c[:,:,720:1104],np.repeat(sample["uve_features"][-1:].numpy()[None],3,axis=1))
        and np.all(c[:,:,1104:]==1), "Actual trace UVE is not last observed feature")
    times=sample["history_timestamp_s"].numpy();can=sample["history_speed_timestamp_s"].numpy();speed=sample["history_speed_mps"].numpy()
    cutoff=float(sample["cutoff_timestamp_s"])
    check(times.shape==can.shape==speed.shape==(4,) and all(np.isfinite(v).all() for v in (times,can,speed))
        and np.all(np.diff(times)>0) and np.all(np.diff(can)>=0) and np.all(times<=cutoff+1e-6)
        and abs(times[-1]-cutoff)<=1e-6 and np.all(times-can>=-1e-6) and np.all(times-can<=.1+1e-6), "Future/stale trace observation")
    keys={"generated","prefix","velocity"}|{f"actual_dit_{i}_{k}" for i in range(1,slot+1) for k in ("x","time","condition")}
    check(set(outputs)==keys and all(v.dtype==np.float32 and np.isfinite(v).all() for v in outputs.values()), "Actual trace outputs/precision/finite differ")
    g,v,prefix=(outputs[k] for k in ("generated","velocity","prefix"))
    check(g.shape==v.shape==seed.shape and prefix.shape==(1,48,slot-1,16,28), "Actual generated/prefix shapes differ")
    for index in range(1,slot+1):
        past=prefix if index==2 else seed[:,:,:0]
        x=np.concatenate((seed,past,p[:,:,index:index+1]),axis=2)
        t=np.zeros((1,index+1),np.float32);t[:,-1]=.5
        check(np.array_equal(outputs[f"actual_dit_{index}_x"],x)
            and np.array_equal(outputs[f"actual_dit_{index}_time"],t)
            and np.array_equal(outputs[f"actual_dit_{index}_condition"],c[:,:index+1]), "Actual DiT call violated seed/generated-prefix/P/time/condition")
    check(np.array_equal(g,p[:,:,slot:slot+1]+np.float32(.5)*v), "Saved G=P+.5v identity differs")
    y=sample["target_latents"][:,:,slot:slot+1].numpy()
    mse=float(np.mean(np.square(v-np.float32(2)*(y-p[:,:,slot:slot+1])),dtype=np.float64))
    clean=float(np.mean(np.square(g-y),dtype=np.float64))
    check(np.isclose(mse,row["latent_velocity_loss"],rtol=2e-5,atol=2e-6)
        and np.isclose(clean,row["clean_latent_mse"],rtol=2e-5,atol=2e-6)
        and np.isclose(mse,4*clean,rtol=2e-5,atol=2e-6), "Actual velocity/current-label arithmetic differs")


def verify_preflight(config, parent, ids, inv, check, *, inspect_arrays=True):
    import copy
    binding=config["pilot_preflight"];pre=resolve(binding["directory"])
    names=("plan.json","results.json","initialization.json")
    check(binding["status"]=="ready" and binding["sha256"]=={n:digest(pre/n) for n in names}, "Preflight three-file binding changed")
    plan,result,initial=[json.loads((pre/n).read_text()) for n in names]
    contract=copy.deepcopy(config);contract.pop("pilot_preflight");contract["experiment_selection"].pop("decision",None)
    check(plan["schema"]=="miniworld-residual-perceptual-pilot-preflight-plan-v1"
        and plan["training_contract"]==contract and plan["code_sha256"]==config["code_sha256"], "Preflight training contract differs")
    expected={k:state_digest(parent[k]) for k in STATE_KEYS}
    check(initial["actual_equals_parent"] is True and initial["state_sha256"]==binding["state_sha256"]==expected, "Preflight complete initial state differs")
    check(result["schema"]=="miniworld-residual-perceptual-pilot-preflight-v1" and result["status"]=="passed"
        and result["arm"]==config["arm"] and result["plan_sha256"]==digest(pre/"plan.json")
        and result["initialization_sha256"]==digest(pre/"initialization.json")
        and result["training_only"] is True and result["no_checkpoint_saved"] is True
        and result["frozen_all_parameters_buffers_scale_unchanged"] is True
        and result["frozen_before_sha256"]==result["frozen_after_sha256"]
        and result["flow_parity_applicable"] is False, "Invalid completed preflight")
    order=np.random.default_rng(np.random.SeedSequence([17,2])).permutation(len(ids));artifacts={}
    check(len(plan["steps"])==len(result["rows"])==2, "Require both active tasks")
    for index,(task,row) in enumerate(zip(plan["steps"],result["rows"])):
        expected_task={"global_step":START+index,"sample_id":ids[int(order[index])],"current_slot":index+1,"gaussian_noise_used":False}
        check(task==expected_task and all(row[k]==v for k,v in task.items()), "Preflight epoch2 task identity differs")
        check((row["arm"],row["loss_kind"],row["time"],row["rgb_weight"],row["perceptual_weight"])
            ==(config["arm"],KIND,.5,.5,ARMS[config["arm"]]), "Preflight arm weights differ")
        check(row["teacher_prefix"] is False and row["actual_generated_prefix_detached"] is True
            and row["dit_and_vae_prefix_equal"] is True and row["generated_identity_max_abs_error"]==0
            and row["actual_forward_grad_modes"]==([True] if index==0 else [False,True])
            and row["frozen_parameters_unchanged"] is True and row["flow_parity_applicable"] is False, "Preflight actual prefix differs")
        weighted=row["latent_velocity_loss"]+.5*row["rgb_loss"]+ARMS[config["arm"]]*row["perceptual_loss"]
        check(np.isclose(row["total_loss"],weighted,rtol=2e-6,atol=2e-6), "Actual preflight arm loss arithmetic differs")
        for key in ("total_loss","gradient_norm_before_clip","forward_seconds","backward_seconds","instrumented_step_seconds","peak_cuda_allocated_bytes","peak_cuda_reserved_bytes"):
            check(np.isfinite(row[key]) and row[key]>0, "Missing real finite preflight measurements")
        for group in ("uve","lora"):
            check(row[group]["all_gradients_finite"] is True and np.isfinite(row[group]["gradient_l1"]) and row[group]["gradient_l1"]>0
                and row["trainable_before_sha256"][group]!=row["trainable_after_sha256"][group], "Preflight trainable group did not update")
        check(row["source_cache_sha256"]==inv["cache_rows"][task["sample_id"]]["sha256"], "Preflight cache identity differs")
        check(set(row["artifacts"])=={"inputs","outputs"}, "Actual preflight evidence missing")
        for entry in row["artifacts"].values():
            item=(pre/entry["path"]).resolve()
            check(item.is_relative_to(pre.resolve()) and digest(item)==entry["sha256"], "Actual preflight artifact changed")
            artifacts[entry["path"]]=entry["sha256"]
        if inspect_arrays:
            arrays={}
            for kind,entry in row["artifacts"].items():
                with np.load(pre/entry["path"],allow_pickle=False) as values: arrays[kind]={k:values[k].copy() for k in values.files}
                check(entry["tensor_sha256"]=={k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in arrays[kind].items()}, "Trace per-tensor bytes differ")
            sid=task["sample_id"];data_run=resolve(config["data_run"]);cache=inv["cache_rows"][sid]
            check(inv["data_rows"][sid]["eval_partition"]==cache["partition"]=="train", "Only train trace payloads allowed")
            cache_path=data_run/"cache"/cache["file"]
            check(digest(cache_path)==cache["sha256"], "Actual trace training cache changed")
            sample=torch.load(cache_path,map_location="cpu",weights_only=True)
            sidecar=resolve(config["static_prior_cache"]["directory"])
            check(digest(sidecar/"index.json")==config["static_prior_cache"]["index_sha256"], "Trace prior index changed")
            index_data=json.loads((sidecar/"index.json").read_text());prior_row=next(r for r in index_data["samples"] if r["sample_id"]==sid)
            check(prior_row["partition"]=="train" and prior_row["source_cache_sha256"]==cache["sha256"]
                and digest(sidecar/prior_row["file"])==prior_row["sha256"], "Actual trace prior source changed")
            saved_prior=torch.load(sidecar/prior_row["file"],map_location="cpu",weights_only=True)
            prior=saved_prior["static_prior"]
            check(hashlib.sha256(prior.numpy().tobytes()).hexdigest()==prior_row["prior_tensor_sha256"], "Actual trace prior tensor hash differs")
            verify_trace_arrays(arrays["inputs"],arrays["outputs"],row,sample,prior,check)
    return artifacts


def audit(run):
    from prepare_miniworld_optimize_cache import inventory
    began=time.monotonic();check=Checks();run=resolve(run).resolve()
    check(not torch.cuda.is_initialized(), "CPU audit must not initialize CUDA")
    pending=readiness(run)
    if pending["missing"]:raise FileNotFoundError("Pilot artifacts pending: "+str(pending["missing"]))
    output=run/AUDIT_FILE
    if output.exists():raise FileExistsError("Preserve completed training audit")
    torch.set_num_threads(2)
    pp=run/"experiment-plan.json";config=json.loads(pp.read_text())["config"]
    data_run=resolve(config["data_run"]);inv=inventory(data_run,partitions={"train"})
    inherited=bind_parent(config,data_run,inv,check);parent=inherited["state"]
    code_hashes(config["code_sha256"],check)
    for name,value in config["code_sha256"].items():
        check(digest(run/"provenance/source-snapshot"/name)==value,"Pilot source snapshot differs")
    data=inv["data_rows"];ids=sorted(sid for sid,row in data.items() if row["eval_partition"]=="train")
    check(config["manifest_sha256"]==inv["manifest_sha256"] and config["cache_index_sha256"]==inv["cache_index_sha256"], "Pilot data identity changed")
    train_days={data[s]["recording_day"] for s in ids};held_days={r["recording_day"] for r in data.values() if r["eval_partition"]!="train"}
    check(len(ids)==1024 and train_days==set(config["current_training_recording_days"])
        and not set(config["training_recording_days"])&held_days, "Training/ancestor days cross held-out days")
    artifacts=verify_preflight(config,parent,ids,inv,check)
    initial_path=run/"training/initialization.pt";initial=torch.load(initial_path,map_location="cpu",weights_only=True)
    init_identity=json.loads((run/"training/initialization-identity.json").read_text())
    check((initial["step"],initial["parent_step"],initial["resume_start_step"],initial["epoch"],initial["objective_epochs"],initial["arm"])
        ==(START,START,START,2.,0.,config["arm"]), "Initial state boundary differs")
    check(initial["config"]==config and initial["plan_sha256"]==digest(pp) and initial["lora_configuration"]==parent["lora_configuration"], "Initial structure/config differs")
    for key in STATE_KEYS:equal_tree(initial[key],parent[key],check,"initial."+key)
    initial_hashes={k:state_digest(initial[k]) for k in STATE_KEYS}
    check(init_identity=={"actual_equals_parent":True,"state_sha256":initial_hashes},"Initial identity differs")
    restore_cpu_rng(initial,check)
    fp=run/"training/checkpoint-2304.pt";final=torch.load(fp,map_location="cpu",weights_only=True)
    check(final["config"]==config and final["plan_sha256"]==digest(pp),"Final config/plan differs")
    check((final["step"],final["parent_step"],final["resume_start_step"],final["epoch"],final["objective_epochs"],final["arm"])
        ==(END,START,START,2.25,.25,config["arm"]),"Final256-update boundary differs")
    check(final["lora_configuration"]==final["lora"]["_extra_state"]==parent["lora_configuration"]==lora_contract(config),"LoRA structure differs")
    shapes=parameter_shapes(config);uve=final["adapter"];lora={k:v for k,v in final["lora"].items() if k!="_extra_state"}
    for values,expected,label in ((uve,shapes[0],"UVE"),(lora,shapes[1],"LoRA")):
        check(list(values)==list(expected),label+" inventory differs")
        for key,value in values.items():
            check(value.device.type=="cpu" and value.dtype==torch.float32 and tuple(value.shape)==expected[key]
                and torch.isfinite(value).all().item(),label+" invalid parameter")
    verify_optimizer(final["optimizer"],parent["optimizer"]["param_groups"],[*uve.values(),*lora.values()],END,check)
    restore_cpu_rng(final,check)
    for key in RNG_KEYS:equal_tree(final[key],initial[key],check,"unchanged_rng."+key)
    deltas={"uve":state_delta(uve,initial["adapter"]),"lora":state_delta(lora,{k:v for k,v in initial["lora"].items() if k!="_extra_state"})}
    check(all(np.isfinite(v) and v>0 for v in deltas.values()),"Both trainable groups must change")
    lp=run/"training/steps-2048-2304.jsonl";rows=[json.loads(line) for line in lp.read_text().splitlines()]
    verify_rows(rows,ids,data,config["arm"],check)
    rp=run/"training/report-2048-2304.json";report=json.loads(rp.read_text())
    check(report["config"]==config and (report["completed_step"],report["resume_start_step"],report["new_updates_completed"])==(END,START,256),"Report interval/config differs")
    check(report["frozen_parameters_unchanged"] is True and report["test_evaluated"] is False
        and report["initialization_sha256"]==digest(initial_path)
        and report["checkpoints"]==[{"step":END,"sha256":digest(fp)}],"Report state identity differs")
    check(np.isfinite(report["elapsed_seconds"]) and report["elapsed_seconds"]>=rows[-1]["elapsed_seconds"]
        and np.isfinite(report["peak_cuda_allocated_bytes"]) and report["peak_cuda_allocated_bytes"]>0,"Report timing/memory invalid")
    check(report["uve_parameters"]==sum(v.numel() for v in uve.values()) and report["lora_parameters"]==sum(v.numel() for v in lora.values()),"Trainable counts differ")
    check(json.loads((run/"progress.json").read_text())=={"stage":"training_complete","completed":END,"total":END,"new_completed":256,"new_total":256},"Not complete256")
    sidecar=resolve(config["static_prior_cache"]["directory"]);pa=json.loads((sidecar/"audit.json").read_text())
    check(pa["status"]=="passed" and pa["training_windows"]==1024 and pa["identity_sha256"]==config["static_prior_cache"]["identity_sha256"]
        and pa["index_sha256"]==config["static_prior_cache"]["index_sha256"]==digest(sidecar/"index.json"),"Prior-cache audit changed")
    result={"schema":SCHEMA,"status":"passed","checks":check.count,"completed_utc":datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds":time.monotonic()-began,"run":str(run),"arm":config["arm"],"global_start_step":START,"global_end_step":END,
        "new_updates":256,"training_windows":1024,"unique_windows_seen":256,"training_days":len(train_days),
        "checkpoint_sha256":digest(fp),"parent_checkpoint_sha256":inherited["candidate"]["sha256"],"parent_training_audit":inherited["training_audit"],
        "parent_and_initial_UVE_LoRA_Adam_RNG_exact":True,"initial_component_sha256":initial_hashes,
        "final_global_RNG_unchanged_from_initial":True,"sample_order_epoch2_seed17_verified":True,"active_future_labels_verified":True,
        "generated_prefix_records_and_preflight_verified":True,"actual_preflight_traces_verified":2,"gaussian_and_time_draws_used":False,
        "optimizer_states":118,"optimizer_CPU_restore":"passed","CPU_Python_NumPy_RNG_restore":"passed",
        "CUDA_RNG":"CPU byte equality/structure only; not restored on GPU",
        "trainable_delta_L2_from_parent":deltas,"preflight_artifact_sha256":artifacts,
        "source_sha256":{k:digest(v) for k,v in source_bindings(run,data_run,config).items()},
        "gpu_used":False,"cuda_initialized":torch.cuda.is_initialized(),"test_images_or_predictions_read":False,"overall_passed":False,
        "limitations":"No training/gradient replay or quality claim. Parent ancestry and static-prior audit reused through current hashes. Actual two-task preflight and bound source/logs establish generated prefix policy; no per-step tensors saved. CPU-restored RNG and Adam checked; CUDA RNG structure/bytes only. Logged gradient norm is before clipping and may exceed1. LPIPS training/evaluation share SqueezeNet. Each arm can pass its training audit independently; paired fairness is a separate audit."}
    check(not result["cuda_initialized"],"CPU audit initialized CUDA")
    atomic_json(output,result);print(json.dumps({k:result[k] for k in ("status","checks","arm","new_updates","checkpoint_sha256")}),flush=True)
    return result


def read_audited_candidate(run,data_run,inv,*,allow_pending=False):
    """Read-only completed pilot binding for evaluation; no image payloads/GPU."""
    from evaluate_miniworld_lora import validate_candidate
    from miniworld_runtime import BASE
    run=resolve(run).resolve();data_run=resolve(data_run).resolve();check=Checks()
    missing=[n for n in (*REQUIRED,AUDIT_FILE) if not (run/n).is_file()]
    if missing:
        if allow_pending:return {"status":"pending_training_and_audit","ready_for_gpu":False,"missing":missing}
        raise FileNotFoundError("Completed pilot training and independent audit required: "+str(missing))
    config=json.loads((run/"experiment-plan.json").read_text())["config"]
    check(resolve(config["data_run"]).resolve()==data_run,"Pilot data run differs")
    inherited=bind_parent(config,data_run,inv,check);code_hashes(config["code_sha256"],check)
    audit_path=run/AUDIT_FILE;value=json.loads(audit_path.read_text())
    check((value["schema"],value["status"],value["arm"],value["global_start_step"],value["global_end_step"],value["new_updates"],value["training_windows"],value["unique_windows_seen"],value["optimizer_states"])
        ==(SCHEMA,"passed",config["arm"],START,END,256,1024,256,118),"Completed pilot audit contract differs")
    check(resolve(value["run"]).resolve()==run and value["parent_checkpoint_sha256"]==inherited["candidate"]["sha256"]
        and value["parent_training_audit"]==inherited["training_audit"],"Pilot audit parent/run differs")
    for key in ("parent_and_initial_UVE_LoRA_Adam_RNG_exact","final_global_RNG_unchanged_from_initial","sample_order_epoch2_seed17_verified","active_future_labels_verified","generated_prefix_records_and_preflight_verified"):
        check(value[key] is True,"Pilot audit did not establish "+key)
    for key in ("gaussian_and_time_draws_used","gpu_used","cuda_initialized","test_images_or_predictions_read","overall_passed"):
        check(value[key] is False,"Pilot audit scope overclaims "+key)
    check(value["source_sha256"]=={k:digest(v) for k,v in source_bindings(run,data_run,config).items()},"Pilot audit source binding changed")
    check(config["manifest_sha256"]==value["source_sha256"]["manifest"]==inv["manifest_sha256"]
        and config["cache_index_sha256"]==value["source_sha256"]["cache_index"]==inv["cache_index_sha256"],"Pilot audit data binding changed")
    ids=sorted(s for s,r in inv["data_rows"].items() if r["eval_partition"]=="train")
    artifacts=verify_preflight(config,inherited["state"],ids,inv,check,inspect_arrays=False)
    check(artifacts==value["preflight_artifact_sha256"] and value["actual_preflight_traces_verified"]==2,"Actual preflight evidence changed")
    days={r["recording_day"] for r in inv["data_rows"].values() if r["eval_partition"] in ("dev","test")}
    candidate=validate_candidate(run/"training/checkpoint-2304.pt",END,run,inv,days,digest(BASE))
    check(candidate["sha256"]==value["checkpoint_sha256"],"Pilot final checkpoint differs")
    state=torch.load(candidate["path"],map_location="cpu",weights_only=True)
    check((state["parent_step"],state["resume_start_step"],state["arm"])==(START,START,config["arm"]),"Pilot final boundary differs")
    return {"status":"passed","ready_for_gpu":True,"state":state,"config":config,"candidate":candidate,
        "parent":inherited["candidate"],"training_audit":{"path":str(audit_path),"sha256":digest(audit_path),"schema":SCHEMA},
        "preflight_binding":config["pilot_preflight"],"initial_component_sha256":value["initial_component_sha256"],"training_windows":1024}


def compare_arms(left,right,check):
    import copy
    check({left["config"]["arm"],right["config"]["arm"]}==set(ARMS),"Require one control and one perceptual4")
    check(left["parent"]["sha256"]==right["parent"]["sha256"]
        and left["initial_component_sha256"]==right["initial_component_sha256"],"Paired initial full states differ")
    configs=[]
    for v in (left,right):
        c=copy.deepcopy(v["config"])
        for key in ("arm","loss","pilot_preflight"):c.pop(key)
        c["residual"].pop("perceptual_weight");configs.append(c)
    check(configs[0]==configs[1],"Paired configs differ beyond declared arm/preflight/weight")
    rows=[]
    for value in (left,right):
        run=resolve(value["training_audit"]["path"]).parent
        rows.append([json.loads(line) for line in (run/"training/steps-2048-2304.jsonl").read_text().splitlines()])
    check(len(rows[0])==len(rows[1])==256 and [(r["step"],r["sample_id"],r["context_tasks"]) for r in rows[0]]
        ==[(r["step"],r["sample_id"],r["context_tasks"]) for r in rows[1]],"Paired update sample/task order differs")
    return {"same_parent_initial_weights_Adam_RNG":True,"same256_sample_task_order":True,"only_LPIPS_weight_differs":True}


def audit_pair(run,other):
    from prepare_miniworld_optimize_cache import inventory
    run=resolve(run).resolve();other=resolve(other).resolve();check=Checks()
    data_run=resolve(json.loads((run/"experiment-plan.json").read_text())["config"]["data_run"])
    inv=inventory(data_run,partitions={"train"})
    left=read_audited_candidate(run,data_run,inv);right=read_audited_candidate(other,data_run,inv)
    facts=compare_arms(left,right,check);out=run/"paired-training-audit.json"
    if out.exists():raise FileExistsError("Preserve completed pair audit")
    value={"schema":"miniworld-residual-perceptual-pilot-paired-training-audit-v1","status":"passed","checks":check.count,
        "completed_utc":datetime.now(timezone.utc).isoformat(),"global_update_interval":[START,END],"new_updates_per_arm":256,
        **facts,"arms":{v["config"]["arm"]:{"candidate":v["candidate"],"training_audit":v["training_audit"]} for v in (left,right)},
        "audit_code_sha256":digest(Path(__file__)),"gpu_used":False,"cuda_initialized":torch.cuda.is_initialized(),"test_evaluated":False,"overall_passed":False}
    check(not value["cuda_initialized"],"Pair audit initialized CUDA")
    atomic_json(out,value);print(json.dumps({"status":"passed","pair":str(out),"checks":check.count}),flush=True);return value


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run",required=True);p.add_argument("--paired-run")
    p.add_argument("--metadata-only",action="store_true");p.add_argument("--pair-only",action="store_true");args=p.parse_args()
    if args.metadata_only:print(json.dumps(readiness(args.run)),flush=True)
    else:
        if not args.pair_only:audit(args.run)
        if args.paired_run:audit_pair(args.run,args.paired_run)
        elif args.pair_only:p.error("--pair-only requires --paired-run")
