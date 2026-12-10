"""CPU-only localization of saved CUDA ray-encoding numerical differences.

GPU pre-encoding rays were not saved. Their values below are low-frequency
sin/cos inversions with branches chosen using the CPU geometry, not direct GPU
captures. Quantization comparisons are diagnostics, not backend attribution.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch
from audit_miniworld_lora_common import ROOT, digest, resolve
from miniworld_motion_condition import causal_current_speed, forward_w2c_poses
sys.path.insert(0,str(ROOT/"source/MiniWorld"))
from miniworld.conditioning.poses import (downsample_poses_to_latent, _split_pose16,
    _normalize_by_first, _compute_rays, _nerf_pos_encoding)


def encoding_from_saved(condition):
    # [B,T,K*180,H,W] -> [B,T*K,H,W,180], each K is a raw query pose.
    b,t,_,h,w=condition.shape
    return condition[:,:,:720].reshape(b,t,4,180,h,w).permute(0,1,2,4,5,3).reshape(b,t*4,h,w,180)


def invert_fundamental(encoded, reference):
    values=[]
    for offset,ref in ((0,reference[0]),(90,reference[1])):
        sine=encoded[..., [offset+i*15 for i in range(3)]].double()
        cosine=encoded[..., [offset+45+i*15 for i in range(3)]].double()
        estimate=torch.atan2(sine,cosine)/math.pi
        # The fundamental has period two. This chooses a branch only; it does
        # not adjust the small within-branch error being measured.
        estimate=estimate+2*torch.round((ref.double()-estimate)/2)
        values.append(estimate)
    return values


def stats(error):
    flat=error.detach().double().flatten().numpy()
    return {"max_abs":float(np.max(np.abs(flat))),"mean_abs":float(np.mean(np.abs(flat))),
        "rms":float(np.sqrt(np.mean(flat*flat)))}


def run(warm,inputs,data_run):
    warm,inputs,data_run=map(resolve,(warm,inputs,data_run))
    plan=json.loads((warm/"plan.json").read_text());supp=json.loads((inputs/"index.json").read_text())
    if supp["status"]!="complete" or supp["original_sha256"]["plan"]!=digest(warm/"plan.json"):
        raise ValueError("Input reconstruction does not bind this completed warm run")
    index=json.loads((data_run/"cache/index.json").read_text());cache={r["sample_id"]:r for r in index["samples"]}
    ids=[r["sample_id"] for r in plan["samples"]]
    if len(ids)!=32 or [r["sample_id"] for r in supp["samples"]]!=ids:
        raise ValueError("Require the complete matched 32-development cohort")
    rows=[]
    for item in supp["samples"]:
        sid=item["sample_id"]
        if cache[sid]["partition"]!="dev":raise ValueError("Only development sample content allowed")
        cp=data_run/"cache"/cache[sid]["file"]
        if digest(cp)!=cache[sid]["sha256"]:raise ValueError("Cached sample changed")
        sample=torch.load(cp,map_location="cpu",weights_only=True)
        path=inputs/item["file"]
        if digest(path)!=item["sha256"]:raise ValueError("Saved CUDA condition changed")
        with np.load(path,allow_pickle=False) as saved:
            encoded=encoding_from_saved(torch.from_numpy(saved["condition"].copy()))
        speed=causal_current_speed(sample)["speed_mps"]
        raw=forward_w2c_poses(sample["intrinsic"],height=256,width=448,raw_frames=9,
            fps=10.,speed_mps=speed,units_per_meter=plan["scale"],device="cpu")
        grouped=downsample_poses_to_latent(raw,3).reshape(1,12,16)
        R,T,K=_split_pose16(grouped);R,T=_normalize_by_first(R,T)
        origin,direction=_compute_rays(R,T,K,16,28)
        expected=torch.cat([_nerf_pos_encoding(origin,15),_nerf_pos_encoding(direction,15)],dim=-1)
        recovered=invert_fundamental(encoded,(origin,direction))
        # Ray/translation magnitudes in these windows are well within normal
        # fp16 range; rounding to fp16 here simulates a ten-fraction-bit input
        # mantissa and does not change the FP32 exponent in this bounded case.
        rounded=[value.half().float() for value in (origin,direction)]
        quantized=torch.cat([_nerf_pos_encoding(value,15) for value in rounded],dim=-1)
        recovered_encoding=torch.cat([_nerf_pos_encoding(value.float(),15) for value in recovered],dim=-1)
        bands=[]
        for frequency in range(15):
            columns=[offset+frequency+15*axis for offset in (0,45,90,135) for axis in range(3)]
            bands.append({"frequency_index":frequency,"radians_per_model_unit":float(math.pi*2**frequency),
                "cpu_vs_saved_cuda":stats(expected[...,columns]-encoded[...,columns]),
                "ten_bit_rounded_ray_vs_saved_cuda":stats(quantized[...,columns]-encoded[...,columns]),
                "inverted_ray_fp32_reencode_vs_saved_cuda":stats(recovered_encoding[...,columns]-encoded[...,columns])})
        errors={}
        for name,cpu,estimate,rounded_value in zip(("origin_translation","direction"),(origin,direction),recovered,rounded):
            errors[name]={"raw_cpu_value_range":[float(cpu.min()),float(cpu.max())],
                "inverted_gpu_ray_minus_cpu":stats(estimate-cpu),
                "inverted_gpu_ray_minus_ten_bit_rounded_cpu":stats(estimate-rounded_value),
                "cpu_ray_minus_ten_bit_rounded_cpu":stats(cpu-rounded_value)}
        # For identity rotation, camera center C=-T; source units_per_meter
        # remains an arbitrary RE10K scale, not a validated metric conversion.
        rows.append({"sample_id":sid,"speed_mps":speed,"units_per_meter":plan["scale"],
            "last_raw_w2c_translation_cpu":raw[0,-1,4:].reshape(3,4)[:,3].tolist(),
            "last_camera_center_cpu":origin[0,-1,0,0].tolist(),
            "last_camera_center_inverted_saved_cuda":recovered[0][0,-1,0,0].tolist(),
            "unencoded_ray_estimates":errors,"frequency_bands":bands})
    aggregate={name:{field:max(row["unencoded_ray_estimates"][name][field]["max_abs"] for row in rows)
        for field in ("inverted_gpu_ray_minus_cpu","inverted_gpu_ray_minus_ten_bit_rounded_cpu","cpu_ray_minus_ten_bit_rounded_cpu")}
        for name in ("origin_translation","direction")}
    return {"schema":"miniworld-pose-cpu-cuda-numerical-diagnostic-v1","created_utc":datetime.now(timezone.utc).isoformat(),
        "device":"cpu","GPU_used":False,"test_content_read":False,"windows":32,
        "source_sha256":{"diagnostic":digest(__file__),"warm_plan":digest(warm/"plan.json"),
            "input_reconstruction_index":digest(inputs/"index.json"),"cache_index":digest(data_run/"cache/index.json"),
            "pose_source":digest(ROOT/"source/MiniWorld/miniworld/conditioning/poses.py"),
            "condition_source":digest(ROOT/"scripts/miniworld_motion_condition.py")},
        "unencoded_estimate_max_abs":aggregate,
        "frequency_band_max_abs":[{"frequency_index":i,**{key:max(row["frequency_bands"][i][key]["max_abs"] for row in rows)
            for key in ("cpu_vs_saved_cuda","ten_bit_rounded_ray_vs_saved_cuda","inverted_ray_fp32_reencode_vs_saved_cuda")}} for i in range(15)],
        "rows":rows,"limitations":"CUDA unencoded ray/translation tensors were not saved. Their values are inferred from lowest-frequency sine/cosine and a CPU-selected period branch, with float32 trigonometric inversion error. Rounding CPU ray values to ten mantissa bits is a diagnostic hypothesis and does not prove which CUDA operation/backend caused the discrepancy. No source, model, condition or result was modified."}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--warm",type=Path,required=True)
    p.add_argument("--inputs",type=Path,required=True);p.add_argument("--data-run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);args=p.parse_args();torch.set_num_threads(2)
    if args.out.exists():raise FileExistsError("Preserve prior diagnostic")
    value=run(args.warm,args.inputs,args.data_run);args.out.write_text(json.dumps(value,indent=2)+"\n")
    print(json.dumps({"unencoded":value["unencoded_estimate_max_abs"],"bands":value["frequency_band_max_abs"]},indent=2))


if __name__=="__main__":main()
