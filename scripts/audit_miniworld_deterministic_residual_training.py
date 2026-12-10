"""Independent CPU artifact audit for contingent deterministic B1024->2048.

No experiment is selected here. Missing artifacts yield pending metadata only.
The audit does not replay training or claim quality; runtime prefix/clip evidence
comes from source-bound training records and the disposable GPU preflight.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import torch

from audit_miniworld_lora_common import (Checks, digest, resolve, code_hashes,
    parameter_shapes, lora_contract, restore_cpu_rng, state_delta)
from audit_miniworld_image_strong_training import equal_tree, verify_optimizer, bound_old_audit
from prepare_miniworld_optimize_cache import atomic_json
from preflight_miniworld_deterministic_residual import state_digest, SOURCES as PREFLIGHT_SOURCES
from train_miniworld_deterministic_residual import SOURCES as TRAIN_SOURCES

START, END = 1024, 2048
KIND = "deterministic_static_prior_residual"
RNG_KEYS = ("torch_rng_state", "cuda_rng_state", "python_rng_state", "numpy_rng_state")
STATE_KEYS = ("adapter", "lora", "optimizer", *RNG_KEYS)
DIFFERENCES = {"schema", "loss_kind", "loss", "code_sha256", "warm_start", "rho", "flow",
    "time_distribution", "training_tasks", "residual", "updates", "checkpoints",
    "continuation_global_step", "new_updates", "experiment_selection"}
REQUIRED = ("experiment-plan.json", "training/initialization.pt", "training/initialization-identity.json",
    "training/steps-1024-2048.jsonl", "training/checkpoint-2048.pt", "training/report-1024-2048.json")


def readiness(run):
    run = resolve(run)
    missing = [name for name in REQUIRED if not (run/name).is_file()]
    return {"status": "pending_training_artifacts" if missing else "ready_for_cpu_audit",
        "run": str(run), "missing": missing, "audit_passed": False,
        "cuda_initialized": torch.cuda.is_initialized(), "gpu_used": False,
        "experiment_selected_by_audit": False}


def verify_config(config, control, check):
    check((config["schema"], config["loss_kind"], config["continuation_global_step"],
        config["seed"], config["updates"], config["checkpoints"], config["new_updates"])
        == ("miniworld-deterministic-residual-training-v1", KIND, START, 17, END, [END], 1024),
        "Residual objective or fixed update interval differs")
    check({k:v for k,v in config.items() if k not in DIFFERENCES}
        == {k:v for k,v in control.items() if k not in DIFFERENCES}, "Unexpected inherited configuration drift")
    check(not {"auxiliary", "flow", "rho"} & config.keys(), "Flow objective fields entered residual branch")
    r = config["residual"]
    check((r["time"], r["velocity_weight"], r["rgb_weight"], r["perceptual_weight"],
        r["prediction"], r["gaussian_noise_used"], r["teacher_prefix"])
        == (.5, 1., .5, 1., "G=P+.5*v", False, False), "Residual weights or causal objective differs")
    check(r["prefix"] == "Generated slot1 detached for slot2 in both DiT and VAE from the first update",
        "Generated prefix policy differs")
    check(r["decoder"] == "Frozen original FP32 Wan weights and scale; FP32 differentiable active decode",
        "Decoder precision differs")
    check(config["time_distribution"] == "Fixed time .5; no time draw or Gaussian draw"
        and config["gradient_clip"] == 1. and config["task_policy"] == "alternating", "Time, clipping or task policy differs")
    check(set(config["code_sha256"]) == set(TRAIN_SOURCES), "Training source inventory differs")


def verify_rows(rows, controls, ids, data, check):
    check(len(rows) == len(controls) == 1024 and len(ids) == 1024, "Incomplete training interval/cohort")
    check(len({r["sample_id"] for r in rows}) == 1024, "Epoch has duplicated/missing samples")
    order = np.random.default_rng(np.random.SeedSequence([17, 1])).permutation(len(ids))
    for index, (row, other) in enumerate(zip(rows, controls)):
        step = START+index; task = step%2; slot = task+1
        expected = (step+1, ids[int(order[index])], [task])
        check(tuple(row[k] for k in ("step", "sample_id", "context_tasks")) == expected
            == tuple(other[k] for k in ("step", "sample_id", "context_tasks")), "Global sample/task order differs")
        check(data[row["sample_id"]]["eval_partition"] == "train", "Nontraining sample in optimization")
        check(not {"noise_seed", "s", "rho", "flow_loss"} & row.keys(), "Random-flow fields entered deterministic log")
        check((row["loss_kind"], row["prediction_kind"], row["time"], row["current_slot"],
            row["rgb_weight"], row["perceptual_weight"], row["raw_frame_indices"])
            == (KIND, KIND, .5, slot, .5, 1., list(range(1+4*task, 5+4*task))), "Active labels/objective changed")
        check(row["teacher_prefix"] is False and row["gaussian_noise_used"] is False
            and row["generated_prefix_detached"] is True and row["image_supervision_enabled"] is True,
            "Generated-prefix or deterministic policy changed")
        check((row["model_forward_calls"], row["generated_prefix_latents"])
            == (slot, task), "Wrong generated-prefix forward count")
        check(row["seed_source"] == "independent observed latent; static-prior slot0 ignored", "Observed seed policy differs")
        for key in ("loss", "latent_velocity_loss", "rgb_loss", "perceptual_loss", "image_loss_weighted",
                    "gradient_norm", "elapsed_seconds"):
            check(np.isfinite(row[key]) and row[key] >= 0, "Nonfinite/negative logged loss, preclip norm or time")
        for key in ("generated_min", "generated_max", "decoded_min", "decoded_max", "decoded_saturated_fraction"):
            check(np.isfinite(row[key]), "Nonfinite endpoint/decode diagnostic")
        check(row["generated_min"] <= row["generated_max"] and row["decoded_min"] <= row["decoded_max"]
            and 0 <= row["decoded_saturated_fraction"] <= 1, "Invalid endpoint/decode bounds")
        weighted = .5*row["rgb_loss"]+row["perceptual_loss"]
        check(np.isclose(row["image_loss_weighted"], weighted, rtol=1e-5, atol=1e-6)
            and np.isclose(row["loss"], row["latent_velocity_loss"]+weighted, rtol=1e-5, atol=1e-6),
            "Deterministic loss arithmetic differs")
        if index: check(row["elapsed_seconds"] > rows[index-1]["elapsed_seconds"], "Non-increasing training clock")


def verify_selection(selection, data_run, config, parent, ids, check):
    """Independently bind decision, two actual preflight tasks and parent state."""
    path = resolve(selection["path"])
    check(selection["status"] == "ready" and path == data_run/"deterministic-residual-decision.json"
        and digest(path) == selection["sha256"], "Missing/changed selected decision")
    decision = json.loads(path.read_text())
    check((decision["schema"], decision["status"], decision["test_evaluated"], decision["overall_passed"],
        decision["run"], decision["global_update_interval"], decision["time"], decision["rgb_weight"], decision["perceptual_weight"])
        == ("miniworld-deterministic-residual-decision-v1", "selected_for_training", False, False,
            "deterministic-residual", [START, END], .5, .5, 1.), "Different decision objective/budget")
    check(selection["selection"] == decision["selection"] and "not preregistered" in decision["selection"],
        "Development-dependent selection status changed")
    evidence = decision["evidence"]
    check(selection["evidence_sha256"] == evidence, "Decision evidence inventory changed")
    required = {"deterministic-residual-preflight/plan.json", "deterministic-residual-preflight/results.json"}
    check(required <= evidence.keys(), "Missing actual preflight evidence")
    for relative, checksum in evidence.items():
        item = (data_run/relative).resolve()
        check(item.is_relative_to(data_run) and digest(item) == checksum, "Decision evidence changed")
    pre = data_run/"deterministic-residual-preflight"
    plan_path, result_path, init_path = pre/"plan.json", pre/"results.json", pre/"initialization.json"
    plan, result, initial = [json.loads(p.read_text()) for p in (plan_path, result_path, init_path)]
    check(result["schema"] == "miniworld-deterministic-residual-preflight-v1"
        and result["status"] == "passed" and result["training_only"] is True
        and result["no_checkpoint_saved"] is True and result["flow_parity_applicable"] is False
        and result["frozen_all_parameters_buffers_scale_unchanged"] is True
        and result["frozen_before_sha256"] == result["frozen_after_sha256"]
        and result["plan_sha256"] == digest(plan_path), "Invalid preflight result/plan/frozen contract")
    check(plan["schema"] == "miniworld-deterministic-residual-preflight-plan-v1"
        and resolve(plan["data_run"]) == data_run and plan["training_windows"] == 1024,
        "Preflight cohort/config differs")
    check(set(plan["code_sha256"]) == set(PREFLIGHT_SOURCES), "Preflight source inventory differs")
    code_hashes(plan["code_sha256"], check)
    expected = {k:config[k] for k in ("manifest_sha256", "cache_index_sha256", "static_prior_cache", "base_sha256")}
    expected.update(vae_sha256=config["residual"]["vae_sha256"], kind=KIND, time=.5,
        rgb_weight=.5, perceptual_weight=1., perceptual=config["residual"]["perceptual"])
    actual = {k:plan[k] for k in ("manifest_sha256", "cache_index_sha256", "static_prior_cache", "base_sha256", "vae_sha256")}
    actual.update({k:plan["objective"][k] for k in ("kind", "time", "rgb_weight", "perceptual_weight", "perceptual")})
    check(actual == expected == selection["preflight_contract"], "Preflight data/metric/objective differs")
    check(plan["parent"]["sha256"] == selection["preflight_parent_sha256"] == config["warm_start"]["sha256"],
        "Preflight parent differs")
    check(result["initialization_sha256"] == selection["preflight_initialization_sha256"] == digest(init_path)
        and initial["actual_equals_parent"] is True, "Preflight initialization evidence differs")
    expected_state = {k:state_digest(parent[k]) for k in STATE_KEYS}
    check(initial["state_sha256"] == selection["preflight_state_sha256"] == expected_state,
        "Preflight did not inherit all parent Adam/RNG/weights")
    order = np.random.default_rng(np.random.SeedSequence([17, 1])).permutation(len(ids))
    chosen = [ids[int(order[i])] for i in range(2)]
    check(selection["preflight_sample_ids"] == chosen and len(plan["steps"]) == len(result["rows"]) == 2,
        "Preflight must cover both fixed initial tasks")
    for index, (task, row) in enumerate(zip(plan["steps"], result["rows"])):
        step=START+index; slot=index+1
        check((task["global_step"], task["current_slot"], task["sample_id"], row["global_step"], row["current_slot"], row["sample_id"])
            == (step, slot, chosen[index], step, slot, chosen[index]), "Preflight sample/task changed")
        check((row["loss_kind"], row["time"], row["rgb_weight"], row["perceptual_weight"])
            == (KIND, .5, .5, 1.), "Preflight objective differs")
        check(row["teacher_prefix"] is False and row["gaussian_noise_used"] is False
            and row["actual_generated_prefix_detached"] is True and row["dit_and_vae_prefix_equal"] is True
            and row["flow_parity_applicable"] is False and row["generated_identity_max_abs_error"] == 0
            and row["frozen_parameters_unchanged"] is True
            and row["actual_forward_grad_modes"] == ([True] if index == 0 else [False, True]),
            "Preflight actual prefix/gradient identity differs")
        for key in ("forward_seconds", "backward_seconds", "instrumented_step_seconds", "peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes"):
            check(np.isfinite(row[key]) and row[key] > 0, "Missing actual preflight CUDA measurements")
        for group in ("uve", "lora"):
            check(row[group]["all_gradients_finite"] is True and np.isfinite(row[group]["gradient_l1"])
                and row[group]["gradient_l1"] > 0
                and row["trainable_before_sha256"][group] != row["trainable_after_sha256"][group],
                "Preflight trainable group did not update with finite gradients")
    return {"selection_decision":digest(path), "preflight_plan":digest(plan_path),
        "preflight_results":digest(result_path), "preflight_initialization":digest(init_path)}


def audit(run, control_run):
    began=time.monotonic(); check=Checks(); run, control_run=resolve(run),resolve(control_run)
    pending=readiness(run)
    if pending["missing"]: raise FileNotFoundError("Final training evidence pending: "+", ".join(pending["missing"]))
    output=run/"training-audit-1024-2048.json"
    if output.exists(): raise FileExistsError("Preserve existing completed audit evidence")
    torch.set_num_threads(2)
    pp=run/"experiment-plan.json"; cp=control_run/"experiment-plan.json"
    config=json.loads(pp.read_text())["config"]; control_config=json.loads(cp.read_text())["config"]
    verify_config(config,control_config,check)
    data_run=resolve(config["data_run"])
    check(run == data_run/"deterministic-residual", "Unexpected decision-bound run directory")
    code_hashes(config["code_sha256"],check)
    for name,checksum in config["code_sha256"].items():
        check(digest(run/"provenance/source-snapshot"/name)==checksum,"Training source snapshot differs")
    metric=config["residual"]["perceptual"]
    check(metric["name"]=="LPIPS-SqueezeNet" and metric["package_version"]=="0.1.4" and metric["device"]=="cuda",
        "Training perceptual model differs")
    for key in ("trunk_weights","linear_weights"):
        check(digest(resolve(metric[key]["path"]))==metric[key]["sha256"],"Perceptual weights changed")
    for name,checksum in metric["package_code_sha256"].items():
        check(digest(resolve(metric["linear_weights"]["path"]).parents[2]/name)==checksum,"Perceptual source changed")
    root=Path(__file__).resolve().parents[1]
    check(digest(root/"weights/miniworld/Wan2.2_VAE.pth")==config["residual"]["vae_sha256"],"Original VAE bytes changed")
    mp=data_run/"data/manifest.json";ip=data_run/"cache/index.json"
    check(digest(mp)==config["manifest_sha256"] and digest(ip)==config["cache_index_sha256"],"Data identity changed")
    data={r["sample_id"]:r for r in json.loads(mp.read_text())["samples"]}
    ids=sorted(sid for sid,row in data.items() if row["eval_partition"]=="train")
    check(len(ids)==config["windows"]==1024,"Wrong training cohort")
    train_days={data[sid]["recording_day"] for sid in ids};held_days={r["recording_day"] for r in data.values() if r["eval_partition"]!="train"}
    check(not set(config["training_recording_days"]) & held_days and train_days==set(config["current_training_recording_days"]),
        "Ancestry/train and held-out day split differs")
    parent_path=control_run/"training/checkpoint-1024.pt";control_path=control_run/"training/checkpoint-2048.pt"
    parent_binding=bound_old_audit(control_run,START,parent_path,check)
    control_binding=bound_old_audit(control_run,END,control_path,check)
    check(resolve(config["warm_start"]["path"])==parent_path and config["warm_start"]["sha256"]==digest(parent_path),"Wrong B1024 parent")
    parent=torch.load(parent_path,map_location="cpu",weights_only=True)
    selection_hashes=verify_selection(config["experiment_selection"],data_run,config,parent,ids,check)
    initial_path=run/"training/initialization.pt";initial=torch.load(initial_path,map_location="cpu",weights_only=True)
    init_identity_path=run/"training/initialization-identity.json";init_identity=json.loads(init_identity_path.read_text())
    check((initial["step"],initial["parent_step"],initial["resume_start_step"],initial["objective_epochs"])
        ==(START,START,START,0.),"Initial continuation boundary differs")
    check(initial["config"]==config and initial["plan_sha256"]==digest(pp)
        and initial["lora_configuration"]==parent["lora_configuration"],"Initial structure/config differs")
    for key in STATE_KEYS:equal_tree(initial[key],parent[key],check,"initial."+key)
    check(init_identity["actual_equals_parent"] is True
        and init_identity["state_sha256"]=={k:state_digest(initial[k]) for k in STATE_KEYS},"Initialization identity hash differs")
    restore_cpu_rng(initial,check)
    final_path=run/"training/checkpoint-2048.pt";final=torch.load(final_path,map_location="cpu",weights_only=True)
    check(final["config"]==config and final["plan_sha256"]==digest(pp),"Final plan/config differs")
    check((final["step"],final["parent_step"],final["resume_start_step"],final["epoch"],final["objective_epochs"])
        ==(END,START,START,2.,1.),"Final continuation boundary differs")
    check(final["lora_configuration"]==final["lora"]["_extra_state"]==parent["lora_configuration"]==lora_contract(config),"LoRA contract differs")
    uve_shapes,lora_shapes=parameter_shapes(config);uve=final["adapter"];lora={k:v for k,v in final["lora"].items() if k!="_extra_state"}
    for values,shapes,label in ((uve,uve_shapes,"UVE"),(lora,lora_shapes,"LoRA")):
        check(list(values)==list(shapes),label+" parameter inventory differs")
        for key,value in values.items():
            check(value.device.type=="cpu" and value.dtype==torch.float32 and tuple(value.shape)==shapes[key]
                and torch.isfinite(value).all().item(),label+" nonfinite/wrong-shape/wrong-dtype parameter")
    verify_optimizer(final["optimizer"],parent["optimizer"]["param_groups"],[*uve.values(),*lora.values()],END,check)
    restore_cpu_rng(final,check)
    for key in RNG_KEYS:equal_tree(final[key],initial[key],check,"no_global_rng_draws."+key)
    deltas={"uve":state_delta(uve,initial["adapter"]),"lora":state_delta(lora,{k:v for k,v in initial["lora"].items() if k!="_extra_state"})}
    check(all(value>0 and np.isfinite(value) for value in deltas.values()),"Trainable weights unchanged/nonfinite")
    lp=run/"training/steps-1024-2048.jsonl";clp=control_run/"training/steps-1024-2048.jsonl"
    rows=[json.loads(line) for line in lp.read_text().splitlines()];controls=[json.loads(line) for line in clp.read_text().splitlines()]
    verify_rows(rows,controls,ids,data,check)
    rp=run/"training/report-1024-2048.json";report=json.loads(rp.read_text())
    check(report["config"]==config and (report["completed_step"],report["resume_start_step"],report["new_updates_completed"])
        ==(END,START,1024),"Report config/interval differs")
    check(report["frozen_parameters_unchanged"] is True and report["test_evaluated"] is False,"Frozen/test policy differs")
    check(report["initialization_sha256"]==digest(initial_path) and np.isfinite(report["elapsed_seconds"])
        and report["elapsed_seconds"]>=rows[-1]["elapsed_seconds"]
        and np.isfinite(report["peak_cuda_allocated_bytes"]) and report["peak_cuda_allocated_bytes"]>0,"Report initialization/time/memory differs")
    check(report["checkpoints"]==[{"step":END,"sha256":digest(final_path)}],"Final checkpoint/report hash differs")
    check(report["uve_parameters"]==sum(v.numel() for v in uve.values())
        and report["lora_parameters"]==sum(v.numel() for v in lora.values()),"Reported trainable count differs")
    sidecar=config["static_prior_cache"];sidecar_dir=resolve(sidecar["directory"]);pa=sidecar_dir/"audit.json"
    prior_audit=json.loads(pa.read_text())
    check(prior_audit["status"]=="passed" and prior_audit["training_windows"]==1024
        and prior_audit["identity_sha256"]==sidecar["identity_sha256"]
        and prior_audit["index_sha256"]==sidecar["index_sha256"]==digest(sidecar_dir/"index.json"),"Prior-cache audit changed")
    result={"schema":"miniworld-deterministic-residual-training-audit-v1","status":"passed","checks":check.count,
        "completed_utc":datetime.now(timezone.utc).isoformat(),"elapsed_seconds":time.monotonic()-began,"run":str(run),
        "global_start_step":START,"global_end_step":END,"new_updates":1024,"training_windows":1024,
        "training_days":len(train_days),"checkpoint_sha256":digest(final_path),"parent_checkpoint_sha256":digest(parent_path),
        "parent_and_initial_UVE_LoRA_Adam_RNG_exact":True,"final_global_RNG_unchanged_from_initial":True,
        "sample_and_task_identical_to_control":True,"gaussian_and_time_draws_used":False,
        "generated_prefix_records_and_preflight_verified":True,"active_future_labels_verified":True,
        "optimizer_states":118,"optimizer_CPU_restore":"passed","CPU_Python_NumPy_RNG_restore":"passed",
        "CUDA_RNG":"CPU byte equality/structure only; no CUDA initialized or restored",
        "gradient_clip":{"max_norm":1.,"logged_norm":"pre-clipping norm; may exceed1",
            "evidence":"Bound trainer uses clip_grad_norm_(...,1.,error_if_nonfinite=True); no per-update gradient replay"},
        "trainable_delta_L2_from_parent":deltas,"parent_audit":parent_binding,"control_audit":control_binding,
        "source_sha256":{**selection_hashes,"plan":digest(pp),"log":digest(lp),"report":digest(rp),
            "initialization":digest(initial_path),"init_identity":digest(init_identity_path),"checkpoint":digest(final_path),
            "parent_checkpoint":digest(parent_path),"control_checkpoint":digest(control_path),"control_log":digest(clp),
            "manifest":digest(mp),"cache_index":digest(ip),"prior_audit":digest(pa),"audit_code":digest(Path(__file__)),
            "audit_common":digest(Path(__file__).parent/"audit_miniworld_lora_common.py"),
            "state_audit_helper":digest(Path(__file__).parent/"audit_miniworld_image_strong_training.py")},
        "gpu_used":False,"cuda_initialized":torch.cuda.is_initialized(),"test_images_or_predictions_read":False,
        "limitations":"No training replay or quality claim. Generated-prefix and finite/clipping policy validated from bound helper/trainer logs and actual two-task preflight; per-update tensors/gradients not saved. Parent/control and static-prior audits reused through hashes; raw train/cache/prior images not re-read. Global RNG equality does not alone prove absence of local generators; bound source and deterministic log contract provide that additional evidence. LPIPS training/evaluation share SqueezeNet."}
    check(not result["cuda_initialized"],"CPU audit initialized CUDA")
    atomic_json(output,result);print({k:result[k] for k in ("status","checks","new_updates","elapsed_seconds")},flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run",required=True);p.add_argument("--control-run",required=True)
    p.add_argument("--metadata-only",action="store_true");args=p.parse_args()
    if args.metadata_only:print(json.dumps(readiness(args.run)),flush=True)
    else:audit(args.run,args.control_run)
