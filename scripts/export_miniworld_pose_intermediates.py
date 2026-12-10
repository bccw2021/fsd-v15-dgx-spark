"""Four fixed dev windows: directly capture CPU/CUDA unencoded pose/ray stages.

Runs no learned model. Default CUDA must reproduce the saved original condition
hash. A separate IEEE matmul control is diagnostic only and never changes the
frozen condition implementation or previous experiment artifacts.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
from miniworld_runtime import ROOT, setup, sha256, environment
from prepare_miniworld_optimize_cache import inventory, load_sample
from miniworld_motion_condition import forward_w2c_poses, causal_current_speed, condition_for_motion
from evaluate_miniworld_lora_ablations import observed_input, condition_hashes
from evaluate_miniworld_expanded import tensor_digest
from evaluate_miniworld_lora import atomic_npz
from train_miniworld_matched import atomic_json


def stages(sample, scale, device):
    from miniworld.conditioning.poses import (downsample_poses_to_latent,
        _split_pose16, _normalize_by_first, _compute_rays, _nerf_pos_encoding)
    raw=forward_w2c_poses(sample["intrinsic"],height=256,width=448,raw_frames=9,fps=10.,
        speed_mps=causal_current_speed(sample)["speed_mps"],units_per_meter=scale,device=device)
    grouped=downsample_poses_to_latent(raw,3).float().reshape(1,12,16)
    R,T,K=_split_pose16(grouped);R,T=_normalize_by_first(R,T)
    origin,direction=_compute_rays(R,T,K,16,28)
    encoded=torch.cat([_nerf_pos_encoding(origin,15),_nerf_pos_encoding(direction,15)],dim=-1)
    packed=encoded.reshape(1,3,4,16,28,180).permute(0,1,2,5,3,4).reshape(1,3,720,16,28).contiguous()
    return {"raw_pose":raw,"grouped_pose":grouped,"normalized_rotation":R,
        "normalized_w2c_translation":T,"normalized_intrinsic":K,
        "origin":origin,"direction":direction,"encoded_pose":packed}


def flags():
    # PyTorch 2.9+ forbids mixing legacy allow_tf32/get_float32_matmul_precision
    # controls with the new backend-specific precision API. Use only the new
    # API for all reads, mutations and restoration in this diagnostic process.
    return {"global_fp32_precision":torch.backends.fp32_precision,
        "cuda_matmul_fp32_precision":torch.backends.cuda.matmul.fp32_precision,
        "cudnn_conv_fp32_precision":torch.backends.cudnn.conv.fp32_precision,
        "NVIDIA_TF32_OVERRIDE":os.environ.get("NVIDIA_TF32_OVERRIDE")}


def select_matmul_precision(mode, original):
    if mode not in ("cpu", "cuda_original", "cuda_tf32_disabled"):
        raise ValueError("Unknown diagnostic precision arm")
    value = "ieee" if mode == "cuda_tf32_disabled" else original["cuda_matmul_fp32_precision"]
    torch.backends.cuda.matmul.fp32_precision = value
    observed = flags()
    if observed["cuda_matmul_fp32_precision"] != value:
        raise RuntimeError("Requested matmul precision was not applied")
    return observed


def restore_matmul_precision(original):
    torch.backends.cuda.matmul.fp32_precision = original["cuda_matmul_fp32_precision"]
    if flags() != original:
        raise RuntimeError("Diagnostic backend precision flags were not fully restored")


def compare(a,b):
    result={}
    for name in a:
        error=(a[name].double()-b[name].double()).abs().numpy()
        result[name]={"max_abs":float(error.max()),"mean_abs":float(error.mean()),
            "exact":bool(np.array_equal(a[name].numpy(),b[name].numpy()))}
    bands=[]
    for k in range(15):
        columns=[pose*180+offset+axis*15+k for pose in range(4) for offset in (0,45,90,135) for axis in range(3)]
        error=(a["encoded_pose"][:,:,columns].double()-b["encoded_pose"][:,:,columns].double()).abs()
        bands.append({"frequency_index":k,"max_abs":float(error.max()),"mean_abs":float(error.mean())})
    return {"stage_errors":result,"frequency_bands":bands}


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--warm",type=Path,required=True);p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--data-run",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists() and any(args.out.iterdir()):raise FileExistsError("Choose a new diagnostic directory")
    setup();plan=json.loads((args.warm/"plan.json").read_text());supp=json.loads((args.inputs/"index.json").read_text())
    if supp["status"]!="complete" or supp["original_sha256"]["plan"]!=sha256(args.warm/"plan.json"):
        raise ValueError("Supplemental condition does not bind the original run")
    inv=inventory(args.data_run,partitions={"dev"})
    if any(plan[key]!=inv[key] for key in ("manifest_sha256","cache_index_sha256")):
        raise ValueError("Frozen data/cache changed")
    for name,digest in plan["code_sha256"].items():
        if sha256(ROOT/name)!=digest:raise ValueError("Frozen source changed: "+name)
    allids=[row["sample_id"] for row in plan["samples"]]
    routes=sorted({row["route"] for row in plan["samples"]})
    ids=[next(row["sample_id"] for row in plan["samples"] if row["route"]==route) for route in routes]
    if len(ids)!=4 or ids!=plan["preview_ids"]:raise ValueError("Use the original four predetermined first-route windows")
    recon={row["sample_id"]:row for row in supp["samples"]}
    old_flags=flags();args.out.mkdir(parents=True,exist_ok=True);rows=[]
    try:
        for sid in ids:
            sample=observed_input(load_sample(args.data_run,inv,sid))
            arms={};mode_flags={}
            for mode,device in (("cpu","cpu"),("cuda_original","cuda"),("cuda_tf32_disabled","cuda")):
                mode_flags[mode]=select_matmul_precision(mode,old_flags)
                with torch.autocast("cuda",enabled=False):
                    values=stages(sample,plan["scale"],device)
                    condition,_=condition_for_motion(sample,rollout_frames=3,units_per_meter=plan["scale"],device=device)
                if not torch.equal(values["encoded_pose"],condition[:,:,:720]):
                    raise ValueError("Stage reconstruction does not exactly match frozen public condition path")
                if mode=="cuda_original" and any(recon[sid][key]!=value for key,value in condition_hashes(condition).items()):
                    raise ValueError("Current default CUDA no longer matches original saved condition")
                values={key:value.detach().cpu() for key,value in values.items()}
                path=args.out/f"{sid}__{mode}.npz";atomic_npz(path,**{key:value.numpy() for key,value in values.items()})
                arms[mode]=values
                rows.append({"sample_id":sid,"mode":mode,"file":path.name,"sha256":sha256(path),
                    "tensor_sha256":{key:tensor_digest(value) for key,value in values.items()},"backend_flags":mode_flags[mode]})
            rows.append({"sample_id":sid,"comparison":{
                "cuda_original_minus_cpu":compare(arms["cuda_original"],arms["cpu"]),
                "cuda_tf32_disabled_minus_cpu":compare(arms["cuda_tf32_disabled"],arms["cpu"]),
                "cuda_original_minus_tf32_disabled":compare(arms["cuda_original"],arms["cuda_tf32_disabled"])}})
    finally:
        restore_matmul_precision(old_flags)
    output={"schema":"miniworld-direct-pose-stage-diagnostic-v1","status":"complete",
        "created_utc":datetime.now(timezone.utc).isoformat(),"sample_ids":ids,"scale":plan["scale"],
        "environment":environment(),"original_backend_flags":old_flags,"rows":rows,
        "source_sha256":{"diagnostic":sha256(__file__),"warm_plan":sha256(args.warm/"plan.json"),
            "inputs_index":sha256(args.inputs/"index.json"),"pose_source":sha256(ROOT/"source/MiniWorld/miniworld/conditioning/poses.py"),
            "condition_source":sha256(ROOT/"scripts/miniworld_motion_condition.py")},
        "limitations":"Post-run intermediate capture, no model or VAE inference. Default CUDA exactly matches original condition hash. TF32-disabled results are an explicitly changed runtime diagnostic, not a replacement for any training/evaluation condition."}
    atomic_json(args.out/"index.json",output)
    print(json.dumps({"status":"complete","windows":4,"flags":old_flags,"index_sha256":sha256(args.out/"index.json")}),flush=True)


if __name__=="__main__":main()
