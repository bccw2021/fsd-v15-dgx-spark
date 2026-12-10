"""Bounded CPU audit of image-strong global1024->2048 continuation.

Historical parent/control audits are hash-bound and reused. This script
independently checks the new initialization, complete update sequence, final
weights, all Adam moments and CPU-restorable RNG states, without model replay.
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
from prepare_miniworld_optimize_cache import atomic_json

START, END = 1024, 2048
RNG_KEYS = ("torch_rng_state", "cuda_rng_state", "python_rng_state", "numpy_rng_state")
DIFFERENCES = {"schema", "loss_kind", "loss", "code_sha256", "warm_start", "auxiliary", "continuation_global_step", "experiment_selection"}


def verify_selection(selection, data_run, check):
    """Independent binding of the post-dev choice, without importing the trainer."""
    path = resolve(selection["path"])
    check(path.resolve() == (data_run / "image-supervision-decision-2048.json").resolve(), "Selection from another data run")
    check(digest(path) == selection["sha256"], "Selection decision bytes changed")
    value = json.loads(path.read_text()); choice = value["next_experiment"]
    check((value["schema"], value["status"], value["test_evaluated"], value["overall_passed"])
          == ("miniworld-image-supervision-decision-v1", "continue_optimization", False, False), "Wrong decision state")
    check((choice["run"],choice["rgb_weight"],choice["perceptual_weight"],choice["flow_weight"],choice["global_update_interval"])
          == ("image-strong",.5,1.,1.,[1024,2048]), "Strong-image fixed weights or budget differ")
    check((selection["rgb_weight"],selection["perceptual_weight"],selection["flow_weight"],selection["global_update_interval"])
          == (.5,1.,1.,[1024,2048]), "Recorded selection weights or interval differ")
    check(selection["selection"] == choice["selection"] and "not preregistered" in choice["selection"]
          and selection["classification"] == "data-dependent development experiment; not preregistered", "Selection status misrepresented")
    expected = {"image-auxiliary-evaluation-2048/results.json", "image-auxiliary-evaluation-2048/audit.json",
        "image-auxiliary/training-audit-1024-2048.json", "image-gradient-diagnostic/results.json"}
    check(set(value["evidence"]) == expected and selection["evidence_sha256"] == value["evidence"], "Choice evidence inventory differs")
    for relative, checksum in value["evidence"].items():
        evidence = (data_run / relative).resolve()
        check(evidence.is_relative_to(data_run.resolve()) and digest(evidence) == checksum, "Selection evidence changed")
    return selection


def equal_tree(left, right, check, name):
    check(type(left) is type(right), name + " type differs")
    if isinstance(left, torch.Tensor):
        check(left.device.type == right.device.type == "cpu", name + " must be CPU")
        check(left.dtype == right.dtype and left.shape == right.shape and torch.equal(left,right), name + " tensor differs")
    elif isinstance(left, dict):
        check(left.keys() == right.keys(), name + " keys differ")
        for key in left: equal_tree(left[key],right[key],check,name+"."+str(key))
    elif isinstance(left, (tuple,list)):
        check(len(left) == len(right), name + " length differs")
        for index,(a,b) in enumerate(zip(left,right)): equal_tree(a,b,check,name+"."+str(index))
    else: check(left == right, name + " value differs")


def verify_optimizer(optimizer, parent_groups, parameters, step, check):
    """Independently require all118 final moments and restore on isolated CPU parameters."""
    check(len(parameters) == 118 and len(optimizer["param_groups"]) == 2, "Wrong trainable/optimizer count")
    equal_tree(optimizer["param_groups"],parent_groups,check,"optimizer.groups")
    flat = [pid for group in optimizer["param_groups"] for pid in group["params"]]
    check(flat == list(range(118)) and set(optimizer["state"]) == set(flat), "Missing/extra/reordered Adam states")
    for pid,value in enumerate(parameters):
        moment = optimizer["state"][pid]
        check(set(moment) == {"step","exp_avg","exp_avg_sq"}, "Unexpected Adam fields")
        counter = moment["step"]
        check(isinstance(counter,torch.Tensor) and counter.device.type == "cpu" and counter.numel() == 1
              and torch.isfinite(counter).all().item() and counter.item() == step, "Invalid final Adam counter")
        for key in ("exp_avg","exp_avg_sq"):
            v = moment[key]
            check(v.device.type == "cpu" and v.dtype == value.dtype == torch.float32 and v.shape == value.shape
                  and torch.isfinite(v).all().item(), "Invalid final Adam moment: " + key)
        check((moment["exp_avg_sq"] >= 0).all().item(), "Negative Adam variance")
    isolated = [torch.nn.Parameter(p.clone()) for p in parameters]
    restored = torch.optim.AdamW([{"params":isolated[:6]}, {"params":isolated[6:]}])
    restored.load_state_dict(optimizer)
    check(len(restored.state) == 118, "CPU optimizer restore incomplete")
    equal_tree(restored.state_dict(),optimizer,check,"optimizer.roundtrip")


def bound_old_audit(run, step, checkpoint, check):
    path = run / f"training-audit-0-{step}.json"; value = json.loads(path.read_text())
    check(value["status"] == "passed" and value["updates"] == step, "Required parent/control audit missing")
    check(value["source_sha256"]["plan"] == digest(run / "experiment-plan.json"), "Prior audit plan binding changed")
    check(digest(Path(__file__).parent / "audit_miniworld_prior_bridge_training.py") == value["source_sha256"]["audit_code"],
          "Prior audit code changed")
    check({r["step"]:r["sha256"] for r in value["checkpoints"]}[step] == digest(checkpoint), "Previously audited checkpoint changed")
    return {"path":str(path),"sha256":digest(path)}


def audit(run, control_run):
    began=time.monotonic(); check=Checks(); run,control_run=resolve(run),resolve(control_run)
    final_path=run/"training/checkpoint-2048.pt"; report_path=run/"training/report-1024-2048.json"
    output=run/"training-audit-1024-2048.json"
    if output.exists(): raise FileExistsError("Preserve existing completed audit evidence")
    if not final_path.exists() or not report_path.exists(): raise FileNotFoundError("Auxiliary2048 final checkpoint/report still pending")
    torch.set_num_threads(2)
    pp=run/"experiment-plan.json"; config=json.loads(pp.read_text())["config"]
    cp=control_run/"experiment-plan.json"; control_config=json.loads(cp.read_text())["config"]
    check((config["schema"],config["loss_kind"],config["continuation_global_step"],config["rho"],config["seed"])
          == ("miniworld-bridge-image-strong-v1","image_strong",START,.5,17), "Unexpected auxiliary contract")
    check({k:v for k,v in config.items() if k not in DIFFERENCES} == {k:v for k,v in control_config.items() if k not in DIFFERENCES},
          "Unexpected control/auxiliary configuration difference")
    aux=config["auxiliary"];metric=aux["perceptual"]
    check((aux["rgb_weight"],aux["perceptual_weight"],aux["clean_estimate"])
          ==(.5,1.,"x_hat = x_t + rho*s*predicted_v_t"),"Auxiliary objective configuration differs")
    check(aux["decoder"]=="Frozen original FP32 Wan weights/scale and FP32 differentiable decoding; autocast disabled",
          "Auxiliary decoder precision differs")
    check(digest(Path(__file__).resolve().parents[1]/"weights/miniworld/Wan2.2_VAE.pth")==aux["vae_sha256"],
          "Auxiliary VAE weight bytes changed")
    check(metric["name"]=="LPIPS-SqueezeNet" and metric["package_version"]=="0.1.4" and metric["device"]=="cuda",
          "Auxiliary perceptual model differs")
    for key in ("trunk_weights","linear_weights"):
        check(digest(resolve(metric[key]["path"]))==metric[key]["sha256"],"Auxiliary perceptual weights changed")
    for name,checksum in metric["package_code_sha256"].items():
        check(digest(resolve(metric["linear_weights"]["path"]).parents[2]/name)==checksum,"Auxiliary perceptual code changed")
    code_hashes(config["code_sha256"],check)
    for name,checksum in config["code_sha256"].items():
        check(digest(run/"provenance/source-snapshot"/name)==checksum,"Training source snapshot differs")
    selection = verify_selection(config["experiment_selection"], resolve(config["data_run"]), check)
    data_run=resolve(config["data_run"]); mp=data_run/"data/manifest.json"; ip=data_run/"cache/index.json"
    check(digest(mp)==config["manifest_sha256"] and digest(ip)==config["cache_index_sha256"],"Data identity changed")
    data={r["sample_id"]:r for r in json.loads(mp.read_text())["samples"]}
    ids=sorted(sid for sid,row in data.items() if row["eval_partition"]=="train")
    check(len(ids)==config["windows"]==1024,"Wrong training cohort")
    train_days={data[sid]["recording_day"] for sid in ids}; held_days={r["recording_day"] for r in data.values() if r["eval_partition"]!="train"}
    check(not train_days & held_days,"Train/held-out day overlap")
    parent_path=control_run/"training/checkpoint-1024.pt"; control_path=control_run/"training/checkpoint-2048.pt"
    parent_binding=bound_old_audit(control_run,START,parent_path,check)
    control_binding=bound_old_audit(control_run,END,control_path,check)
    check(resolve(config["warm_start"]["path"]).resolve()==parent_path.resolve()
          and config["warm_start"]["sha256"]==digest(parent_path),"Wrong initial B1024 checkpoint")
    parent=torch.load(parent_path,map_location="cpu",weights_only=True)
    control=torch.load(control_path,map_location="cpu",weights_only=True)
    initial_path=run/"training/initialization.pt"; initial=torch.load(initial_path,map_location="cpu",weights_only=True)
    check((initial["step"],initial["parent_step"],initial["resume_start_step"])==(START,START,START),"Initialization step differs")
    check(initial["config"]==config and initial["plan_sha256"]==digest(pp),"Initialization plan/config differs")
    check(initial["lora_configuration"]==parent["lora_configuration"],"Initialization LoRA structure differs")
    for key in ("adapter","lora","optimizer",*RNG_KEYS): equal_tree(initial[key],parent[key],check,"initial."+key)
    restore_cpu_rng(initial,check)
    final=torch.load(final_path,map_location="cpu",weights_only=True)
    check(final["config"]==config and final["plan_sha256"]==digest(pp),"Final plan/config differs")
    check((final["step"],final["parent_step"],final["resume_start_step"],final["epoch"])==(END,START,START,2.),"Final continuation boundary differs")
    check(final["lora_configuration"]==final["lora"]["_extra_state"]==parent["lora_configuration"]==lora_contract(config),"LoRA contract differs")
    uve_shapes,lora_shapes=parameter_shapes(config)
    uve=final["adapter"];lora={k:v for k,v in final["lora"].items() if k!="_extra_state"}
    for values,shapes,label in ((uve,uve_shapes,"UVE"),(lora,lora_shapes,"LoRA")):
        check(list(values)==list(shapes),label+" parameter inventory differs")
        for key,value in values.items():
            check(value.device.type=="cpu" and value.dtype==torch.float32 and tuple(value.shape)==shapes[key]
                  and torch.isfinite(value).all().item(),label+" nonfinite or wrong shape/dtype")
    verify_optimizer(final["optimizer"],parent["optimizer"]["param_groups"],[*uve.values(),*lora.values()],END,check)
    equal_tree(final["optimizer"]["param_groups"],control["optimizer"]["param_groups"],check,"control.optimizer.groups")
    restore_cpu_rng(final,check)
    del control
    deltas={"uve":state_delta(uve,initial["adapter"]),"lora":state_delta(lora,{k:v for k,v in initial["lora"].items() if k!="_extra_state"})}
    check(all(value>0 for value in deltas.values()),"Trainable weights did not change from parent")
    lp=run/"training/steps-1024-2048.jsonl"; clp=control_run/"training/steps-1024-2048.jsonl"
    rows=[json.loads(line) for line in lp.read_text().splitlines()];controls=[json.loads(line) for line in clp.read_text().splitlines()]
    check(len(rows)==len(controls)==1024,"Incomplete training interval")
    order=np.random.default_rng(np.random.SeedSequence([17,1])).permutation(len(ids))
    check(len({r["sample_id"] for r in rows})==1024,"Missing/duplicate epoch sample")
    for index,(row,other) in enumerate(zip(rows,controls)):
        step=START+index;task=step%2;expected=(step+1,ids[int(order[index])],[task],18+step)
        keys=("step","sample_id","context_tasks","noise_seed")
        check(tuple(row[k] for k in keys)==tuple(other[k] for k in keys)==expected,"Global sample/task/noise sequence differs")
        check(data[row["sample_id"]]["eval_partition"]=="train" and row["loss_kind"]==config["loss_kind"] and row["rho"]==.5,"Wrong training input/objective")
        for key in ("loss","gradient_norm","flow_loss","rgb_loss","perceptual_loss","elapsed_seconds"):
            check(np.isfinite(row[key]) and row[key]>=0,"Nonfinite/negative logged loss/gradient/time")
        check((row["rgb_weight"],row["perceptual_weight"],row["image_weight"],row["current_slot"],row["raw_frame_indices"])
              ==(.5,1.,1.,task+1,list(range(1+4*task,5+4*task))),"Active future labels or weights differ")
        check(np.isfinite(row["time"]) and 0<=row["time"]<=.5 and np.isfinite(row["s"]) and 0<=row["s"]<=1
              and abs(row["time"]-.5*row["s"])<1e-7,"Flow time differs")
        check(np.isclose(row["loss"],row["flow_loss"]+.5*row["rgb_loss"]+row["perceptual_loss"],rtol=1e-5,atol=1e-6),"Total loss arithmetic differs")
        if index:check(row["elapsed_seconds"]>rows[index-1]["elapsed_seconds"],"Training clock did not increase")
    report=json.loads(report_path.read_text())
    check(report["config"]==config and report["completed_step"]==END and report["resume_start_step"]==START,"Report interval/config differs")
    check(report["initialization_sha256"]==digest(initial_path) and report["elapsed_seconds"]>=rows[-1]["elapsed_seconds"],"Report initialization/time differs")
    check(report["checkpoints"]==[{"step":END,"sha256":digest(final_path)}],"Final checkpoint/report hash differs")
    check(report["uve_parameters"]==sum(v.numel() for v in uve.values())
          and report["lora_parameters"]==sum(v.numel() for v in lora.values()),"Reported trainable parameter count differs")
    sidecar=config["static_prior_cache"];sidecar_dir=resolve(sidecar["directory"])
    prior_audit_path=sidecar_dir/"audit.json";prior_audit=json.loads(prior_audit_path.read_text())
    check(prior_audit["status"]=="passed" and prior_audit["training_windows"]==1024
          and prior_audit["identity_sha256"]==sidecar["identity_sha256"]
          and prior_audit["index_sha256"]==sidecar["index_sha256"]==digest(sidecar_dir/"index.json"),"Shared prior-cache audit changed")
    result={"schema":"miniworld-image-strong-training-audit-v1","status":"passed","checks":check.count,
        "completed_utc":datetime.now(timezone.utc).isoformat(),"elapsed_seconds":time.monotonic()-began,
        "global_start_step":START,"global_end_step":END,"new_updates":1024,"training_windows":1024,
        "training_days":len(train_days),"parent_and_initial_UVE_LoRA_Adam_RNG_exact":True,
        "sample_task_noise_identical_to_control":True,"active_future_RGB_labels_verified":True,
        "optimizer_states":118,"optimizer_CPU_restore":"passed","CPU_Python_NumPy_RNG_restore":"passed",
        "CUDA_RNG":"CPU tensor structure checked; no CUDA initialized or RNG restoration on GPU",
        "trainable_delta_L2_from_parent":deltas,"parent_audit":parent_binding,"control_audit":control_binding,
        "weight_selection":selection,
        "source_sha256":{"selection_decision":selection["sha256"],"plan":digest(pp),"log":digest(lp),"report":digest(report_path),"initialization":digest(initial_path),
            "checkpoint":digest(final_path),"parent_checkpoint":digest(parent_path),"control_checkpoint":digest(control_path),
            "control_log":digest(clp),"manifest":digest(mp),"cache_index":digest(ip),"prior_audit":digest(prior_audit_path),
            "audit_code":digest(Path(__file__)),"audit_common":digest(Path(__file__).parent/"audit_miniworld_lora_common.py")},
        "gpu_used":False,"cuda_initialized":torch.cuda.is_initialized(),"test_images_or_predictions_read":False,
        "limitations":"Historical ancestor/control and prior-cache audits reused through their exact checkpoint/plan/index bindings; raw training/cache/priors and historical ancestry were not re-read. New final optimizer moments and RNG independently checked on CPU. No update replay, GPU RNG restore, quality or generalization claim."}
    check(not result["cuda_initialized"],"CPU audit initialized CUDA")
    atomic_json(output,result);print({k:result[k] for k in ("status","checks","new_updates","elapsed_seconds")},flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run",required=True);p.add_argument("--control-run",required=True)
    args=p.parse_args();audit(args.run,args.control_run)
