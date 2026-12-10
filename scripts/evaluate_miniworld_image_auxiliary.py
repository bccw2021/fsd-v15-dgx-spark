"""Paired flow-only/image-auxiliary continuations on the fixed newdev32.

Both arms must start at the identical B1024 UVE/LoRA/Adam/RNG state and use
global steps 1024..2047. Only the supervised objective changes. The audited
warm500 reference supplies 256 historical rows; this script generates 64 new
rows with identical causal inputs, rho=.5, eight steps, CFG1 and FP32 decoding.
No sealed-test payload is opened and development results cannot pass the gate.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import sys
import time

import numpy as np
import torch

from miniworld_runtime import ROOT, BASE, VAE, setup, environment, sha256
from miniworld_lora import inject_attention_lora
from miniworld_causal_warm_start import encode_observed_static_prior
from evaluate_miniworld_lora import validate_candidate, atomic_npz
from evaluate_miniworld_lora_extension import copy_verified
from evaluate_miniworld_lora_ablations import (newdev_ids, require_dev, observed_input,
    build_condition, condition_hashes, noise_for, sample_provenance)
from evaluate_miniworld_lora_warm_start import (current_rgb, prior_contract,
    initialization_hashes, generate_warm)
from evaluate_miniworld_prior_bridge import (SOURCES as BRIDGE_EVAL_SOURCES,
    WARM_MODES, METRICS, read_warm_reference, reused_rows, inside, verify_prior_exact,
    validate_paired_inputs)
from evaluate_miniworld_motion import MotionEngine, contact
from evaluate_miniworld_expanded import score_prediction
from prepare_miniworld_optimize_cache import inventory, load_sample, canonical_hash
from train_miniworld_image_auxiliary import SOURCES as AUXILIARY_TRAIN_SOURCES, validate_parent
from train_miniworld_prior_bridge import SOURCES as BRIDGE_TRAIN_SOURCES
from train_miniworld_lora import verify_code
from run_miniworld_expanded import sample_order
from summarize_miniworld_expanded import route_bootstrap
from train_miniworld_matched import atomic_json

ARMS = ("bridge", "image_auxiliary")
STEP = 2048
START = 1024
RNG_KEYS = ("torch_rng_state", "cuda_rng_state", "python_rng_state", "numpy_rng_state")
INITIAL_KEYS = ("adapter", "lora", "optimizer", *RNG_KEYS)
CONFIG_DIFFERENCES = {"schema", "loss_kind", "loss", "code_sha256", "warm_start",
                      "auxiliary", "continuation_global_step"}
SOURCES = tuple(dict.fromkeys((*BRIDGE_EVAL_SOURCES, *AUXILIARY_TRAIN_SOURCES,
    "scripts/evaluate_miniworld_image_auxiliary.py")))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bridge-run", type=Path, required=True)
    p.add_argument("--auxiliary-run", type=Path, required=True)
    p.add_argument("--step", type=int, choices=(STEP,), default=STEP)
    p.add_argument("--data-run", type=Path, required=True)
    p.add_argument("--warm-reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--metadata-only", action="store_true",
                   help="Validate completed control and auxiliary initialization; allow auxiliary checkpoint pending")
    return p


def same_tree(left, right):
    if type(left) is not type(right): return False
    if isinstance(left, torch.Tensor):
        return left.dtype == right.dtype and left.shape == right.shape and torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same_tree(left[k], right[k]) for k in left)
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(same_tree(a, b) for a, b in zip(left, right))
    return left == right


def tree_digest(value):
    """Stable type/shape-aware digest of CPU checkpoint state, not torch.save bytes."""
    digest = hashlib.sha256()
    def visit(item):
        if isinstance(item, torch.Tensor):
            digest.update(json.dumps(["tensor", str(item.dtype), list(item.shape)]).encode())
            digest.update(item.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(item, dict):
            digest.update(b"dict{")
            for key in sorted(item, key=lambda k: (type(k).__name__, str(k))): visit(key); visit(item[key])
            digest.update(b"}")
        elif isinstance(item, (tuple, list)):
            digest.update(type(item).__name__.encode() + b"[")
            for sub in item: visit(sub)
            digest.update(b"]")
        else:
            digest.update(json.dumps([type(item).__name__, item], allow_nan=False).encode())
    visit(value)
    return digest.hexdigest()


def validate_configuration_pair(control, auxiliary, parent_candidate, reference):
    if (control["schema"], control["loss_kind"], control["rho"], control["seed"], control["windows"],
            control["task_policy"], control["units_per_meter"], control["updates"], control["checkpoints"]) != (
            "miniworld-static-prior-bridge-lora-v1", "bridge", .5, 17, 1024, "alternating", .01, 4096, [1024, 2048, 4096]):
        raise ValueError("Control is not the fixed original bridge experiment")
    if (control["warm_start"]["sha256"] != reference["parent"]["sha256"]
            or Path(control["warm_start"]["path"]).resolve() != Path(reference["parent"]["path"]).resolve()):
        raise ValueError("Bridge ancestry does not start from audited warm500")
    if (auxiliary["schema"], auxiliary["loss_kind"], auxiliary["continuation_global_step"]) != (
            "miniworld-bridge-image-auxiliary-v1", "bridge_image_auxiliary", START):
        raise ValueError("Auxiliary family or continuation boundary differs")
    if ({k:v for k,v in control.items() if k not in CONFIG_DIFFERENCES}
            != {k:v for k,v in auxiliary.items() if k not in CONFIG_DIFFERENCES}):
        raise ValueError("Paired configurations differ beyond the explicit loss/provenance allowlist")
    warm = auxiliary["warm_start"]
    if (warm["sha256"] != parent_candidate["sha256"]
            or Path(warm["path"]).resolve() != Path(parent_candidate["path"]).resolve()
            or warm["training_provenance"] != parent_candidate["training_provenance"]
            or warm["parent_lora_configuration"] != parent_candidate["lora_configuration"]
            or warm["parameters"] != "UVE adapter AND attention LoRA"
            or warm["optimizer"] != "inherit step1024 Adam exactly, paired with flow-only continuation"
            or warm["rng"] != "restore parent's Python/NumPy/Torch CPU/CUDA states after all model initialization"):
        raise ValueError("Auxiliary does not inherit the exact control B1024 parent")
    aux = auxiliary["auxiliary"]
    if (aux["rgb_weight"], aux["perceptual_weight"], aux["vae_sha256"], aux["clean_estimate"], aux["decoder"]) != (
            .05, .1, sha256(VAE), "x_hat = x_t + rho*s*predicted_v_t",
            "Frozen original FP32 Wan weights/scale and FP32 differentiable decoding; autocast disabled"):
        raise ValueError("Auxiliary loss weights, clean estimate or decoder precision differs")
    metric = {**reference["metric"], "device":"cuda", "training_compute":"FP32 forward with gradients to input only"}
    if aux["perceptual"] != metric:
        raise ValueError("Auxiliary perceptual weights or metric implementation differ")
    if (set(control["code_sha256"]) != set(BRIDGE_TRAIN_SOURCES)
            or set(auxiliary["code_sha256"]) != set(AUXILIARY_TRAIN_SOURCES)
            or any(auxiliary["code_sha256"].get(k) != v for k,v in control["code_sha256"].items())):
        raise ValueError("Training source sets changed beyond declared independent auxiliary additions")
    verify_code(control); verify_code(auxiliary)


def check_initialization(initial, parent, config, plan_hash):
    if (initial["step"], initial["parent_step"], initial["resume_start_step"]) != (START, START, START):
        raise ValueError("Auxiliary initialization must be at global step1024")
    if initial["config"] != config or initial["plan_sha256"] != plan_hash:
        raise ValueError("Auxiliary initialization is not bound to its frozen plan")
    if initial["lora_configuration"] != parent["lora_configuration"]:
        raise ValueError("Initial LoRA structure differs")
    for key in INITIAL_KEYS:
        if not same_tree(initial[key], parent[key]):
            raise ValueError(f"Auxiliary initialization differs from B1024: {key}")
    return {key: tree_digest(parent[key]) for key in INITIAL_KEYS}


def read_training_interval(run, state, ids, mode):
    run = Path(run)
    if state["step"] != STEP or state["resume_start_step"] != START:
        raise ValueError("Candidate must represent uninterrupted1024->2048 continuation")
    if (not state["optimizer"]["state"]
            or any(int(v["step"]) != STEP for v in state["optimizer"]["state"].values())):
        raise ValueError("Candidate Adam history does not reach2048")
    path = run / "training/steps-1024-2048.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) != STEP - START: raise ValueError("Incomplete continuation log")
    for step, row in zip(range(START, STEP), rows):
        if (row["step"], row["sample_id"], row["context_tasks"], row["noise_seed"], row["loss_kind"], row["rho"]) != (
                step+1, sample_order(ids, step, 17), [step%2], 18+step, mode, .5):
            raise ValueError("Continuation sample/task/noise/global-step sequence differs")
        if any(not np.isfinite(row[k]) for k in ("loss", "gradient_norm")):
            raise ValueError("Nonfinite continuation loss/gradient")
        if mode == "bridge_image_auxiliary":
            first = 1 + 4*(step%2)
            if (row["rgb_weight"], row["perceptual_weight"], row["image_weight"], row["current_slot"], row["raw_frame_indices"]) != (
                    .05, .1, 1., step%2+1, list(range(first, first+4))):
                raise ValueError("Auxiliary training changed active RGB labels or loss weights")
            if any(not np.isfinite(row[k]) for k in ("flow_loss", "rgb_loss", "perceptual_loss", "time")):
                raise ValueError("Nonfinite auxiliary evidence")
            if not 0 <= row["time"] <= .5 or not np.isclose(row["loss"], row["flow_loss"]+.05*row["rgb_loss"]+.1*row["perceptual_loss"], atol=1e-6, rtol=1e-5):
                raise ValueError("Auxiliary loss arithmetic or time range differs")
    report_path = run / "training/report-1024-2048.json"
    report = json.loads(report_path.read_text())
    if (report["config"] != state["config"] or report["completed_step"] != STEP
            or report["resume_start_step"] != START
            or report["initialization_sha256"] != sha256(run / "training/initialization.pt")
            or {r["step"]:r["sha256"] for r in report["checkpoints"]}.get(STEP)
                != sha256(run / "training/checkpoint-2048.pt")):
        raise ValueError("Continuation report/checkpoint binding differs")
    return {"training_log_sha256":sha256(path), "training_report_sha256":sha256(report_path),
        "updates":STEP-START, "global_steps":[START,STEP-1], "sample_task_noise_verified":True}


def validate_pair(bridge_run, auxiliary_run, inv, reference, *, allow_pending=False):
    bridge_run, auxiliary_run = Path(bridge_run).resolve(), Path(auxiliary_run).resolve()
    days = {r["recording_day"] for r in inv["data_rows"].values() if r["eval_partition"] in ("dev","test")}
    ids = sorted(sid for sid,r in inv["data_rows"].items() if r["eval_partition"] == "train")
    if len(ids) != 1024: raise ValueError("Require exactly1024 original training windows")
    base_hash = sha256(BASE); parent_path = bridge_run / "training/checkpoint-1024.pt"
    parent_candidate = validate_candidate(parent_path, START, bridge_run, inv, days, base_hash)
    parent = torch.load(parent_path,map_location="cpu",weights_only=True); validate_parent(parent)
    control_path = bridge_run / "training/checkpoint-2048.pt"
    control_candidate = validate_candidate(control_path, STEP, bridge_run, inv, days, base_hash)
    control = torch.load(control_path,map_location="cpu",weights_only=True)
    if control["config"] != parent["config"]: raise ValueError("Control continuation configuration changed")
    aux_plan_path = auxiliary_run / "experiment-plan.json"
    aux_config = json.loads(aux_plan_path.read_text())["config"]
    validate_configuration_pair(control["config"],aux_config,parent_candidate,reference)
    initial_path = auxiliary_run / "training/initialization.pt"
    initial = torch.load(initial_path,map_location="cpu",weights_only=True)
    hashes = check_initialization(initial,parent,aux_config,sha256(aux_plan_path))
    sidecar = parent["config"]["static_prior_cache"]; index_path = Path(sidecar["directory"])/"index.json"
    index = json.loads(index_path.read_text())
    if (sha256(index_path) != sidecar["index_sha256"] or index["status"] != "complete"
            or index["identity_sha256"] != sidecar["identity_sha256"]
            or canonical_hash(index["identity"]) != sidecar["identity_sha256"]):
        raise ValueError("Shared training prior sidecar identity changed")
    provenance = {"parent":parent_candidate, "initial_component_sha256":hashes,
        "auxiliary_initialization_sha256":sha256(initial_path), "auxiliary_plan_sha256":sha256(aux_plan_path),
        "allowed_config_differences":sorted(CONFIG_DIFFERENCES), "same_initial_UVE_LoRA_Adam_RNG":True,
        "control_start_evidence":"B1024 checkpoint, frozen runner exact resume, final resume_start_step1024 and bound continuation log/report",
        "bridge":read_training_interval(bridge_run,control,ids,"bridge")}
    candidates,states = {"bridge":control_candidate},{"bridge":control}
    path = auxiliary_run / "training/checkpoint-2048.pt"
    if not path.exists():
        if not allow_pending: raise FileNotFoundError("Auxiliary2048 must complete before paired GPU evaluation")
        provenance.update(status="pending_auxiliary2048", ready_for_gpu=False)
        return candidates,states,provenance
    candidate = validate_candidate(path,STEP,auxiliary_run,inv,days,base_hash)
    auxiliary = torch.load(path,map_location="cpu",weights_only=True)
    if auxiliary["config"] != aux_config: raise ValueError("Auxiliary final checkpoint configuration differs")
    if any(not same_tree(state["optimizer"]["param_groups"],parent["optimizer"]["param_groups"])
           for state in (control,auxiliary)):
        raise ValueError("Optimizer groups/hyperparameters differ from shared parent")
    provenance["image_auxiliary"] = read_training_interval(auxiliary_run,auxiliary,ids,"bridge_image_auxiliary")
    candidates["image_auxiliary"],states["image_auxiliary"] = candidate,auxiliary
    provenance.update(status="passed",ready_for_gpu=True)
    return candidates,states,provenance


def run_pair(samples, *, prepare, install, predict, record):
    for sample in samples: require_dev(sample)
    if not samples: raise ValueError("Empty development cohort")
    for sample in samples:
        source = observed_input(sample)
        condition,noise,prior,metadata = prepare(sample)
        for arm in ARMS:
            install(arm)
            prediction,latents,timing = predict(source,condition,noise,prior)
            record(sample,arm,prediction,latents,{**metadata,**timing,
                "standalone_inference_seconds_including_prior_encode": metadata["prior_encode_seconds"]+metadata["condition_seconds"]+timing["generation_seconds"]})


def summarize(rows,samples):
    new_modes = tuple(f"{arm}{STEP}_rho0.5" for arm in ARMS); modes = (*WARM_MODES,*new_modes)
    lookup = {(r["sample_id"],r["mode"]):r for r in rows}
    expected = {(s["sample_id"],m) for s in samples for m in modes}
    if len(rows) != len(lookup) or set(lookup) != expected: raise ValueError("Missing/extra/duplicate evaluation rows")
    identities = {s["sample_id"]:s for s in samples}
    for row in rows:
        require_dev(row)
        if (any(row[k] != identities[row["sample_id"]][k] for k in ("route","recording_day"))
                or row["evaluated_frame_indices"] != list(range(1,9)) or any(not np.isfinite(row[k]) for k in METRICS)):
            raise ValueError("Evaluation cohort or metric frame identity differs")
        if row["mode"] in new_modes:
            if (row["sampling_steps"],row["cfg"],row["vae_dtype"],row["start_noise_time"]) != (8,1.,"float32",.5):
                raise ValueError("Fixed generation contract differs")
            costs = [row[k] for k in ("prior_encode_seconds","condition_seconds","generation_seconds")]
            if any(not np.isfinite(x) or x < 0 for x in costs) or abs(sum(costs)-row["standalone_inference_seconds_including_prior_encode"]) > 1e-9:
                raise ValueError("Each arm must include full current prior and condition cost")
            validate_paired_inputs(row,lookup[row["sample_id"],"t0_0.5"])
    routes = sorted({s["route"] for s in samples})
    per_route = {m:{route:{k:float(np.mean([r[k] for r in rows if r["mode"]==m and r["route"]==route]))
        for k in METRICS} for route in routes} for m in modes}
    means = {m:{k:float(np.mean([per_route[m][r][k] for r in routes])) for k in METRICS} for m in modes}
    comparisons = {m:{other:{k:{**route_bootstrap([per_route[m][r][k]-per_route[other][r][k] for r in routes],samples=10000,seed=17),
        "per_route":{r:per_route[m][r][k]-per_route[other][r][k] for r in routes}} for k in METRICS}
        for other in modes if other!=m} for m in new_modes}
    timing_keys = ("generation_seconds","prior_encode_seconds","condition_seconds","standalone_inference_seconds_including_prior_encode")
    timing = {m:{k:{"p50":float(np.median([r[k] for r in rows if r["mode"]==m])),
        "p95":float(np.percentile([r[k] for r in rows if r["mode"]==m],95)),
        "max":float(max(r[k] for r in rows if r["mode"]==m))} for k in timing_keys} for m in new_modes}
    return {"summary":means,"per_route":per_route,"paired_differences":comparisons,"timing_seconds":timing,
        "bootstrap_draws":10000,"bootstrap_seed":17,"aggregation":"Future1..8 per window; four equally weighted routes",
        "reference_timings_are_historical":True,"test_evaluated":False,"overall_passed":False,
        "limitations":"Development selection only; four-route bootstrap. Auxiliary training uses the evaluation LPIPS backbone. Historical times are not a controlled speed comparison. Current time includes complete prior encoding and condition construction but excludes existing UVE/seed encoding, RGB conversion/transfer, metrics and I/O."}


@torch.inference_mode()
def main():
    args = parser().parse_args()
    inv = inventory(args.data_run,partitions={"dev"})
    ids = newdev_ids(inv,json.loads(Path(inv["manifest_path"]).read_text()))
    reference = read_warm_reference(args.warm_reference,inv,ids)
    candidates,states,training_provenance = validate_pair(args.bridge_run,args.auxiliary_run,inv,reference,allow_pending=args.metadata_only)
    if args.metadata_only:
        print(json.dumps({"status":training_provenance["status"],"ready_for_gpu":training_provenance["ready_for_gpu"],
            "windows":len(ids),"candidates":candidates,"training_provenance":training_provenance,
            "warm_audit_sha256":reference["audit_sha256"],"cuda_initialized":torch.cuda.is_initialized()}),flush=True)
        return
    if args.out.exists() and any(args.out.iterdir()): raise FileExistsError("Use a fresh evaluation directory")
    if sha256(VAE) != inv["cache_index"]["identity"]["vae_sha256"]: raise ValueError("Original VAE identity differs")
    samples = [load_sample(args.data_run,inv,sid) for sid in ids]
    provenance = [sample_provenance(s,inv) for s in samples]
    if provenance != reference["samples"]: raise ValueError("Observed sample provenance differs from audited warm reference")
    previews = [next(s["sample_id"] for s in samples if s["route"]==r) for r in sorted({s["route"] for s in samples})]
    if previews != reference["preview_ids"]: raise ValueError("Fixed first-window previews changed")
    identity = {k:reference[k] for k in ("directory","audit_sha256","plan_sha256","results_sha256","rows_sha256")}
    plan = {"schema":"miniworld-image-auxiliary-development-v1","created_utc":datetime.now(timezone.utc).isoformat(),
        "command":shlex.join([sys.executable,*sys.argv]),"cohort":"newdev32","samples":provenance,
        "manifest_sha256":inv["manifest_sha256"],"cache_index_sha256":inv["cache_index_sha256"],
        "candidates":candidates,"training_provenance":training_provenance,"warm_reference":identity,
        "warm_reference_source_sha256":reference["source_sha256"],"reference_artifact_hashes":reference["raw_files"],
        "reused_rows":256,"new_rows":64,"sampling_steps":8,"cfg":1.,"vae_dtype":"float32","rho":.5,"scale":.01,"seed":17,
        "metric_frames":list(range(1,9)),"preview_ids":previews,"bootstrap_draws":10000,"bootstrap_seed":17,
        "prior_policy":"New current-RGB repeated9 FP32 prior, bitwise equal to audited warm prior; full measured encode cost charged to each arm",
        "inference_policy":"Only observed input allowlist, independent seed and generated KV prefix; no teacher labels reach sampler",
        "timing_scope":"Synchronized8-step sampling+FP32stream decode, plus full prior+condition. Existing UVE/seed encode, RGB conversion/transfer, metrics and I/O excluded. Warm256 timing historical.",
        "code_sha256":{name:sha256(ROOT/name) for name in SOURCES}}
    args.out.mkdir(parents=True,exist_ok=True);atomic_json(args.out/"plan.json",plan)
    for raw in reference["raw_files"]:
        copy_verified(inside(reference["directory"],raw["file"]),args.out/raw["file"],raw["sha256"])
    for sample in samples:
        with np.load(args.out/"raw"/f"{sample['sample_id']}__truth.npz",allow_pickle=False) as value:
            if not np.array_equal(value["truth"],sample["rgb"].numpy()): raise ValueError("Copied truth differs from development sample")
    setup();engine=MotionEngine(inv);engine.vae.dtype=torch.float32
    if engine.metric_identity != reference["metric"]: raise ValueError("Metric implementation or weights changed")
    cfg=candidates["bridge"]["lora_configuration"]
    if candidates["image_auxiliary"]["lora_configuration"] != cfg: raise ValueError("Paired LoRA structures differ")
    lora=inject_attention_lora(engine.model,rank=cfg["rank"],alpha=cfg["alpha"])
    if lora.configuration()!=cfg: raise ValueError("Installed LoRA differs")
    rows=reused_rows(reference);encoder_records=[];input_files=[]
    def install(arm):
        if sha256(candidates[arm]["path"])!=candidates[arm]["sha256"]:raise ValueError("Candidate changed during evaluation")
        lora.load_state_dict(states[arm]["lora"],strict=True)
        engine.states["motion"]=states[arm]["adapter"];engine.active=None;engine.activate("motion");engine.model.eval()
    def prepare(sample):
        sid=sample["sample_id"];source=observed_input(sample);seed=source["initial_latent"].to("cuda")
        torch.cuda.synchronize();began=time.perf_counter();condition,meta=build_condition(source,"correct",.01)
        torch.cuda.synchronize();condition_seconds=time.perf_counter()-began
        noise,noise_seed=noise_for(source)
        if meta["query_offsets_s"]!=[i/10 for i in range(9)]:raise ValueError("Physical query times changed")
        frame=current_rgb(sample);torch.cuda.synchronize();began=time.perf_counter()
        with torch.autocast("cuda",enabled=False):prior,metadata=encode_observed_static_prior(engine.vae,frame)
        torch.cuda.synchronize();seconds=time.perf_counter()-began
        metadata.update(prior_contract(prior,seed),**verify_prior_exact(prior,reference,sid))
        metadata.update(sample_id=sid,prior_encode_seconds=seconds,encode_count_for_window=1,condition_seconds=condition_seconds,
            condition_metadata=meta,noise_seed=noise_seed,**condition_hashes(condition),**initialization_hashes(seed,noise,prior,.5))
        validate_paired_inputs(metadata,reference["lookup"][sid,"t0_0.5"])
        if metadata["observed_rgb_sha256"]!=reference["prior_encodings"][sid]["observed_rgb_sha256"]:raise ValueError("Prior observed RGB changed")
        path=args.out/"reencoded-priors"/f"{sid}.npz";atomic_npz(path,static_prior=prior.cpu().numpy())
        metadata.update(prior_file=str(path.relative_to(args.out)),prior_file_sha256=sha256(path))
        path=args.out/"inputs"/f"{sid}.npz"
        atomic_npz(path,condition=condition.float().cpu().numpy(),gaussian_noise=noise.float().cpu().numpy(),
            initial_latent=seed.float().cpu().numpy(),observed_rgb=frame.numpy())
        input_files.append({"sample_id":sid,"file":str(path.relative_to(args.out)),"sha256":sha256(path)})
        encoder_records.append(dict(metadata));atomic_json(args.out/"prior-encodings.json",encoder_records);atomic_json(args.out/"input-files.json",input_files)
        return condition,noise,prior,metadata
    with (args.out/"rows.jsonl").open("x") as log:
        for row in rows:log.write(json.dumps(row)+"\n")
        log.flush()
        def record(sample,arm,prediction,latents,timing):
            mode=f"{arm}{STEP}_rho0.5";sid=sample["sample_id"]
            validate_paired_inputs(timing,reference["lookup"][sid,"t0_0.5"])
            path=args.out/"raw"/f"{sid}__{mode}.npz";atomic_npz(path,prediction=prediction,latents=latents)
            row={**{k:sample[k] for k in ("sample_id","route","recording_day","partition","split")},"mode":mode,
                **score_prediction(engine.metric,prediction,sample["rgb"].numpy()),**timing,
                "candidate_sha256":candidates[arm]["sha256"],"measurement_origin":"generated_in_this_image_auxiliary_evaluation",
                "generation_timing_is_current_run":True,"raw_file":str(path.relative_to(args.out)),"raw_sha256":sha256(path)}
            rows.append(row);log.write(json.dumps(row)+"\n");log.flush()
            progress={"rows":len(rows),"expected_rows":320,"reused_rows":256,"last":{k:row[k] for k in ("sample_id","mode","lpips","ssim")}}
            atomic_json(args.out/"progress.json",progress);print(json.dumps(progress),flush=True)
        run_pair(samples,prepare=prepare,install=install,predict=lambda source,c,n,p:generate_warm(engine,source,c,n,p,.5),record=record)
    summary=summarize(rows,samples)
    for sid in previews:
        with np.load(args.out/"raw"/f"{sid}__truth.npz",allow_pickle=False) as v:arrays={"truth":v["truth"].copy()}
        for mode in ("repeat_current","lora500_scale0.01","static_prior_decode","t0_0.5",*(f"{arm}{STEP}_rho0.5" for arm in ARMS)):
            with np.load(args.out/"raw"/f"{sid}__{mode}.npz",allow_pickle=False) as v:arrays[mode]=v["prediction"].copy()
        contact(args.out/f"{sid}-contact.png",arrays)
    for name,digest in plan["code_sha256"].items():
        if sha256(ROOT/name)!=digest:raise ValueError("Source changed during evaluation: "+name)
    atomic_json(args.out/"results.json",{"plan":plan,"rows":rows,**summary,"prior_encodings":encoder_records,"input_files":input_files,
        "metric":engine.metric_identity,"environment":environment(),"reference_artifact_hashes":reference["raw_files"],
        "raw_files":[{"sample_id":r["sample_id"],"mode":r["mode"],"file":r["raw_file"],"sha256":r["raw_sha256"]} for r in rows],
        "selection_is_final_test_authorization":False})
    atomic_json(args.out/"progress.json",{"stage":"complete","rows":320,"reused_rows":256,"new_rows":64})
    print(json.dumps(summary["summary"],indent=2),flush=True)


if __name__=="__main__":main()
