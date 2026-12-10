"""Fixed-B1024 training-gradient decomposition on eight predefined train windows.

No optimizer is constructed and no parameters are updated. The frozen image
loss helper runs unchanged except for a temporary, finally-restored wrapper
that captures its two differentiable image scalars. Five ordinary backwards
on the same graph support the original reentrant checkpoint implementation.
Results describe local un-clipped parameter gradients, not Adam update sizes,
validation quality, or a new auxiliary-weight selection.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import itertools
import json
from pathlib import Path
import shlex
import sys
import time
import traceback

import numpy as np
import torch

import miniworld_image_auxiliary_training as helper
from miniworld_runtime import ROOT,VAE,setup,environment,sha256,load_model
from miniworld_conditioned import inject_uve_conditioner
from miniworld_lora import inject_attention_lora
from miniworld_motion_condition import condition_for_motion
from miniworld_prior_bridge_training import prior_bridge_flow_loss
from prepare_miniworld_static_prior_cache import load_static_prior,tensor_sha
from prepare_miniworld_optimize_cache import canonical_hash
from train_miniworld_matched import data_access,atomic_json
from train_miniworld_image_auxiliary import SOURCES as TRAIN_SOURCES,config_for
from train_miniworld_prior_bridge import initialize_both
from train_miniworld_lora import restore_rng,verify_trainable_set
from measure_miniworld_perceptual import load_metric
from run_miniworld_expanded import sample_order
from evaluate_miniworld_lora import atomic_npz

STEPS=tuple(range(1024,1032))
COMPONENTS=("flow","weighted_rgb","weighted_lpips","combined_image","total")
RGB_WEIGHT=.05
LPIPS_WEIGHT=.1
SOURCES=tuple(dict.fromkeys((*TRAIN_SOURCES,"scripts/diagnose_miniworld_image_gradients.py")))


@contextmanager
def capture_image_losses():
    """Capture the original tensors exactly once; restore even on exceptions."""
    original=helper.image_losses;captured={}
    def capture(*args,**kwargs):
        if captured:raise RuntimeError("Expected exactly one image_losses call")
        rgb,perceptual=original(*args,**kwargs)
        captured.update(rgb=rgb,perceptual=perceptual)
        return rgb,perceptual
    helper.image_losses=capture
    try:yield captured
    finally:helper.image_losses=original


def loss_components(total,captured):
    if set(captured)!={"rgb","perceptual"}:raise ValueError("Missing original image scalars")
    rgb,perceptual=captured["rgb"],captured["perceptual"]
    if any(not isinstance(x,torch.Tensor) or x.ndim or not x.requires_grad or not torch.isfinite(x)
           for x in (total,rgb,perceptual)):
        raise ValueError("Require finite differentiable scalar losses")
    weighted_rgb=RGB_WEIGHT*rgb;weighted_lpips=LPIPS_WEIGHT*perceptual
    # Derivatives of the image terms cancel. FP32 scalar/gradient reduction
    # order can leave rounding differences, which are reported, not hidden.
    return {"flow":total-weighted_rgb-weighted_lpips,"weighted_rgb":weighted_rgb,
        "weighted_lpips":weighted_lpips,"combined_image":weighted_rgb+weighted_lpips,"total":total}


def parameter_layout(groups):
    result={};seen=set()
    for group,named in groups.items():
        offset=0;rows=[]
        for name,p in named:
            if not p.requires_grad or p.dtype!=torch.float32 or id(p) in seen:
                raise ValueError("Gradient groups must contain distinct trainable FP32 parameters")
            seen.add(id(p));rows.append({"name":name,"shape":list(p.shape),"offset":offset,"numel":p.numel()})
            offset+=p.numel()
        if not rows:raise ValueError("Empty gradient parameter group")
        result[group]={"parameters":rows,"numel":offset}
    return result


def backward_vectors(components,groups,synchronize=lambda:None):
    """Use backward, never autograd.grad, to support reentrant checkpoints."""
    if tuple(components)!=COMPONENTS:raise ValueError("Require the fixed five gradient components")
    parameter_layout(groups)
    parameters=[p for named in groups.values() for _,p in named]
    vectors={};times={}
    try:
        for index,name in enumerate(COMPONENTS):
            for p in parameters:p.grad=None
            synchronize();began=time.perf_counter()
            components[name].backward(retain_graph=index<len(COMPONENTS)-1)
            synchronize();times[name]=time.perf_counter()-began
            vectors[name]={}
            for group,named in groups.items():
                if any(p.grad is None or not torch.isfinite(p.grad).all() for _,p in named):
                    raise RuntimeError(f"Missing/nonfinite {name}/{group} gradients")
                vectors[name][group]=torch.cat([p.grad.detach().float().reshape(-1).cpu() for _,p in named])
    finally:
        for p in parameters:p.grad=None
    return vectors,times


def gradient_statistics(vectors):
    if tuple(vectors)!=COMPONENTS:raise ValueError("Incomplete gradient vectors")
    groups=tuple(vectors["flow"])
    if not groups or any(tuple(vectors[c])!=groups for c in COMPONENTS):raise ValueError("Gradient group layouts differ")
    result={}
    for group in (*groups,"all"):
        values={c:(vectors[c][group] if group!="all" else torch.cat([vectors[c][g] for g in groups])).double()
                for c in COMPONENTS}
        if any(v.ndim!=1 or not torch.isfinite(v).all() for v in values.values()):raise ValueError("Invalid CPU gradient vector")
        norms={c:float(torch.linalg.vector_norm(v)) for c,v in values.items()}
        cosines={}
        for a,b in itertools.combinations(COMPONENTS,2):
            denominator=norms[a]*norms[b]
            cosines[a+"__"+b]=None if denominator==0 else float(torch.dot(values[a],values[b])/denominator)
        differences={"combined_image_minus_weighted_sum":values["combined_image"]-values["weighted_rgb"]-values["weighted_lpips"],
            "total_minus_flow_and_image":values["total"]-values["flow"]-values["combined_image"]}
        result[group]={"numel":len(values["flow"]),"l2_norm":norms,"cosine":cosines,
            "image_to_flow_ratio":None if norms["flow"]==0 else norms["combined_image"]/norms["flow"],
            "weighted_rgb_to_flow_ratio":None if norms["flow"]==0 else norms["weighted_rgb"]/norms["flow"],
            "weighted_lpips_to_flow_ratio":None if norms["flow"]==0 else norms["weighted_lpips"]/norms["flow"],
            "linearity_residuals":{k:{"absolute_l2":float(torch.linalg.vector_norm(v)),
                "relative_l2":float(torch.linalg.vector_norm(v))/max(norms["combined_image" if k.startswith("combined") else "total"],1e-30)}
                for k,v in differences.items()}}
    return result


def weights_digest(groups):
    return {g:canonical_hash([{ "name":n,"shape":list(p.shape),"dtype":str(p.dtype),"sha256":tensor_sha(p)}
             for n,p in named]) for g,named in groups.items()}


def parameter_versions(modules):
    return tuple((prefix+"."+n,id(p),p._version) for prefix,module in modules for n,p in module.named_parameters())


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data-run","parent","prior-cache","out"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--metadata-only",action="store_true")
    return p


def main():
    args=parser().parse_args();args.run=args.out/"unused-training-run"
    metric,identity=load_metric(ROOT/".deps/miniworld")
    identity={**identity,"device":"cuda","training_compute":"FP32 forward with gradients to input only"}
    inv,get=data_access(args.data_run,"optimize")
    config,ids,parent,prior_inv=config_for(args,inv,identity)
    selected=[{"global_step":s,"sample_id":sample_order(ids,s,17),"noise_seed":18+s,"current_slot":s%2+1} for s in STEPS]
    if any(inv["data_rows"][r["sample_id"]]["eval_partition"]!="train" for r in selected):raise ValueError("Only fixed training samples allowed")
    if args.metadata_only:
        print(json.dumps({"status":"passed","cuda_initialized":torch.cuda.is_initialized(),"selected":selected,
            "parent_sha256":config["warm_start"]["sha256"],"weight_updates":0,"components":COMPONENTS}),flush=True);return
    if args.out.exists() and any(args.out.iterdir()):raise FileExistsError("Use a fresh gradient-diagnostic directory")
    args.out.mkdir(parents=True,exist_ok=True)
    plan={"schema":"miniworld-image-gradient-plan-v1","created_utc":datetime.now(timezone.utc).isoformat(),
        "command":shlex.join([sys.executable,*sys.argv]),"config":config,"samples":selected,
        "code_sha256":{n:sha256(ROOT/n) for n in SOURCES},"components":COMPONENTS,
        "policy":"Fixed B1024 for all eight windows; no optimizer, no updates; five backwards on one graph per window",
        "weights":{"rgb":RGB_WEIGHT,"lpips":LPIPS_WEIGHT},"parameter_gradients":"FP32 parameters; no clip; vectors saved FP32, statistics accumulated CPU float64",
        "compute":"Original model BF16 autocast; frozen VAE and LPIPS FP32 autocast disabled",
        "scope":"Only train global1024..1031. Local gradient norms/directions do not measure Adam updates, held-out quality or optimal loss weights."}
    atomic_json(args.out/"plan.json",plan);rows=[]
    try:
        setup();model,info=load_model(3,256,448,checkpointing=True)
        uve=inject_uve_conditioner(model);lora=inject_attention_lora(model,rank=8,alpha=8.)
        verify_trainable_set(model.net,uve,lora)
        from miniworld.vae.wan22_vae import Wan2_2_VAE
        vae=Wan2_2_VAE(vae_pth=str(VAE),dtype=torch.float32,device="cuda");vae.model.eval().requires_grad_(False)
        metric.to("cuda").eval().requires_grad_(False)
        initialize_both(uve,lora,parent);restore_rng(parent);del parent
        model.net.train()
        groups={"uve":list(uve.named_parameters()),"lora":list(lora.named_parameters())}
        layout=parameter_layout(groups);atomic_json(args.out/"parameter-layout.json",layout)
        initial_hashes=weights_digest(groups);modules=(("model",model.net),("vae",vae.model),("lpips",metric))
        versions=parameter_versions(modules);original_image_losses=helper.image_losses
        for task in selected:
            step,sid=task["global_step"],task["sample_id"];sample=get(sid)
            if sample["partition"]!="train":raise ValueError("Nontraining sample reached gradient diagnostic")
            prior=load_static_prior(args.prior_cache,prior_inv,sid)
            condition,_=condition_for_motion(sample,rollout_frames=3,units_per_meter=.01)
            model.net.zero_grad(set_to_none=True);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();began=time.perf_counter()
            with capture_image_losses() as captured:
                total,diagnostics=helper.bridge_image_flow_loss(model.net,sample,condition,18+step,step=step,
                    static_prior=prior,vae=vae,perceptual=metric,rho=.5,timestep_shift=model.timestep_shift,
                    rgb_weight=RGB_WEIGHT,perceptual_weight=LPIPS_WEIGHT)
            if helper.image_losses is not original_image_losses:raise RuntimeError("Image loss wrapper was not restored")
            components=loss_components(total,captured);torch.cuda.synchronize();forward_seconds=time.perf_counter()-began
            scalars={k:float(v.detach()) for k,v in components.items()}
            with torch.no_grad():control=prior_bridge_flow_loss(model.net,sample,condition,18+step,step=step,mode="bridge",
                static_prior=prior,rho=.5,timestep_shift=model.timestep_shift)
            control_scalar=float(control);parity=abs(control_scalar-diagnostics["flow_loss"])
            if parity>1e-6:raise RuntimeError("Original frozen FM scalar differs from image helper FM")
            vectors,backward_seconds=backward_vectors(components,groups,torch.cuda.synchronize)
            stats=gradient_statistics(vectors)
            if parameter_versions(modules)!=versions or weights_digest(groups)!=initial_hashes:
                raise RuntimeError("Weights changed in a no-update diagnostic")
            if any(p.grad is not None for _,m in modules for p in m.parameters() if not p.requires_grad):
                raise RuntimeError("Frozen weights acquired gradients")
            path=args.out/"gradients"/f"{step}-{sid}.npz"
            atomic_npz(path,**{c+"__"+g:v.numpy() for c,values in vectors.items() for g,v in values.items()})
            row={**task,**diagnostics,"scalars":scalars,"gradient_statistics":stats,
                "original_flow_scalar":control_scalar,"original_flow_helper_absolute_error":parity,
                "subtracted_flow_scalar_absolute_error":abs(scalars["flow"]-control_scalar),
                "subtracted_flow_scalar_relative_error":abs(scalars["flow"]-control_scalar)/max(abs(control_scalar),1e-30),
                "forward_seconds":forward_seconds,"backward_seconds":backward_seconds,"total_diagnostic_seconds":time.perf_counter()-began,
                "peak_cuda_allocated_bytes":torch.cuda.max_memory_allocated(),"peak_cuda_reserved_bytes":torch.cuda.max_memory_reserved(),
                "condition_sha256":tensor_sha(condition),"prior_sha256":tensor_sha(prior),"observed_seed_sha256":tensor_sha(sample["initial_latent"]),
                "source_cache_sha256":inv["cache_rows"][sid]["sha256"],"gradient_file":str(path.relative_to(args.out)),"gradient_file_sha256":sha256(path),
                "all_weights_unchanged":True,"hook_restored":True,"weight_updates":0}
            rows.append(row);atomic_json(args.out/"progress.json",{"status":"running","completed":len(rows),"total":8,"last":row})
            print(json.dumps({"completed":len(rows),"global_step":step,"all":stats["all"],"seconds":row["total_diagnostic_seconds"]}),flush=True)
            del total,components,captured,vectors,control,condition,prior,sample
        for name,digest in plan["code_sha256"].items():
            if sha256(ROOT/name)!=digest:raise ValueError("Source changed during gradient diagnostic: "+name)
        atomic_json(args.out/"results.json",{"schema":"miniworld-image-gradient-diagnostic-v1","status":"passed",
            "plan_sha256":sha256(args.out/"plan.json"),"rows":rows,"environment":environment(),"model_info":info,
            "parameter_layout_sha256":sha256(args.out/"parameter-layout.json"),"initial_final_weight_sha256":initial_hashes,
            "weight_updates":0,"training_only":True,"test_evaluated":False,"loss_weights_selected":False,
            "note":"Linearity residuals are reported because BF16/reduction order can make combined gradients differ from separate sums; no strict exact-sum assertion."})
        atomic_json(args.out/"progress.json",{"status":"passed","completed":8,"total":8,"weight_updates":0})
    except Exception as error:
        atomic_json(args.out/"results.json",{"schema":"miniworld-image-gradient-diagnostic-v1","status":"failed",
            "plan_sha256":sha256(args.out/"plan.json"),"rows":rows,"error_type":type(error).__name__,"error":str(error),
            "traceback":traceback.format_exc(),"weight_updates":0});raise


if __name__=="__main__":main()
