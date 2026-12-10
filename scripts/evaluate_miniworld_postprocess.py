"""Predeclared old-dev current-frame blending and causal stationary gating.

Run --declare before the matched pilot finishes. Run --evaluate only after its
results.json and all selected NPZ files exist. This is explicit postprocessing
of two fixed generated candidates, not a replacement for model training or an
independent held-out test. Future RGB enters scoring only.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import shlex
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from evaluate_miniworld_expanded import score_prediction
from measure_miniworld_perceptual import load_metric, metric_sanity
from miniworld_geometry_prior import causal_speed
from miniworld_runtime import ROOT, sha256, write_json
from summarize_miniworld_expanded import route_bootstrap


ALPHAS=(.25,.5,.75,1.)
STOP_SPEED_MPS=.1
SOURCE_FILES=("scripts/evaluate_miniworld_postprocess.py","scripts/miniworld_geometry_prior.py",
              "tests/test_miniworld_postprocess.py",
              "scripts/evaluate_miniworld_expanded.py","scripts/measure_miniworld_perceptual.py",
              "scripts/summarize_miniworld_expanded.py","scripts/miniworld_runtime.py")


def postprocess(generated,current,*,alpha,speed_mps,stationary_gate):
    """Explicit uint8 convex blend, optionally copy current at observed stop.

    Only the generated prediction, observed current image and validated past
    scalar speed enter this function. No target frames or future speed inputs.
    The generated seed frame is blended by the same rule; it is excluded from
    all quality scores. np.rint applies round-to-even at exact half integers.
    """
    if generated.dtype!=np.uint8 or generated.ndim!=4 or generated.shape[-1]!=3 or generated.shape[0]<2:
        raise ValueError("Generated video must be uint8 [T,H,W,3]")
    if current.dtype!=np.uint8 or current.shape!=generated.shape[1:]: raise ValueError("Current RGB must match generated spatial grid")
    alpha=float(alpha); speed=float(speed_mps)
    if not math.isfinite(alpha) or not 0<=alpha<=1: raise ValueError("alpha must lie in [0,1]")
    if not math.isfinite(speed) or not 0<=speed<=70: raise ValueError("Observed speed must lie in [0,70] m/s")
    if not isinstance(stationary_gate,bool): raise ValueError("stationary_gate must be bool")
    active=stationary_gate and speed<=STOP_SPEED_MPS
    if active: return np.repeat(current[None],len(generated),axis=0),True
    if alpha==1: return generated.copy(),False
    return np.rint(alpha*generated.astype(np.float64)+(1-alpha)*current[None]).clip(0,255).astype(np.uint8),False


def mode_name(role,alpha,gate): return role+"_alpha"+f"{alpha:g}".replace(".","p")+"_gate"+str(int(gate))


def old_dev_inventory():
    directory=ROOT/"runs/miniworld-motion-20261207"
    mp=directory/"data/manifest.json"; ip=directory/"cache/index.json"
    manifest=json.loads(mp.read_text()); index=json.loads(ip.read_text())
    if index["manifest_sha256"]!=sha256(mp): raise ValueError("Old cache/manifest binding mismatch")
    dev={row["sample_id"]:row for row in manifest["samples"] if row["eval_partition"]=="dev"}
    if len(dev)!=16 or len({row["route"] for row in dev.values()})!=4: raise ValueError("Expected old 16-window/four-route dev")
    return directory,dev,{"manifest_sha256":sha256(mp),"cache_index_sha256":sha256(ip)}


def declare(args):
    _,dev,identity=old_dev_inventory()
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/"plan.json").exists(): raise FileExistsError("Keep existing declaration; do not overwrite")
    plan={"status":"predeclared","created_utc":datetime.now(timezone.utc).isoformat(),"source_directory":str(args.source),
          "old_dev_identity":identity,"sample_ids":sorted(dev),"route_names":sorted({row["route"] for row in dev.values()}),
          "windows":16,"routes":4,"alphas":list(ALPHAS),"stationary_gate_values":[False,True],"stationary_speed_threshold_mps":STOP_SPEED_MPS,
          "roles":["incumbent","dev_selected_matched"],
          "matched_resolution":"Read completed source results.json.selected_by_dev_lpips; verify that it is the minimum matched raw candidate by source old-dev LPIPS with mode-name tie break. No selection using postprocessed results from other raw candidates.",
          "formula":"If gate and latest past CAN speed<=0.1m/s, repeat current observed history_rgb[-1]; otherwise round_to_even(alpha*generated+(1-alpha)*current), uint8. Same formula for seed, excluded from metrics.",
          "stationary_rationale":"Fixed measured near-zero ego speed threshold, not tuned from images or labels; independent objects and illumination may still change while ego stopped.",
          "metrics":"Unchanged existing score_prediction: future1..8 LPIPS-SqueezeNet 0.1.4, RGB SSIM Gaussian11 sigma1.5, PSNR.",
          "comparisons":["candidate minus repeat_current","candidate minus same source raw generation","candidate minus incumbent raw generation"],
          "interval":"Pair by sample; average differences within each whole route, then equal-route mean and percentile bootstrap of four complete route means; 10000 replicates, seed17, 95% CI.",
          "diagnostic_gate":"LPIPS paired CI upper<0 and SSIM paired CI lower>0 versus repeat_current. Report same-source-raw and incumbent comparisons as well. Never call a mean-only improvement a pass.",
          "selection":"Minimum equal-route LPIPS across the predeclared sixteen model/postprocess combinations; mode-name exact tie break. Unadjusted descriptive development CIs; not confirmatory after multiple selection.",
          "interpretation":"Old dev diagnostic and tuning only, not independent validation, not a trained-model replacement, not authorization to read new dev/test.",
          "previews":"Fixed lexicographically first sample per old dev route; every alpha and gate from both source candidates saved losslessly with truth/current.",
          "source_sha256":{name:sha256(ROOT/name) for name in SOURCE_FILES},
          "command":shlex.join(sys.argv)}
    write_json(args.output/"plan.json",plan)
    print(json.dumps({"status":"declared","plan":str(args.output/"plan.json"),"plan_sha256":sha256(args.output/"plan.json")}),flush=True)


def contact(path,arrays):
    modes=("truth","repeat_current")+tuple(mode_name(role,alpha,False) for role in ("incumbent","dev_selected_matched") for alpha in ALPHAS)
    columns=(0,1,2,4,6,8); tw,th,lw,rh=224,128,222,149
    image=Image.new("RGB",(lw+tw*len(columns),rh*len(modes)),"white"); draw=ImageDraw.Draw(image)
    for row,mode in enumerate(modes):
        draw.text((5,row*rh+24),mode,fill="black")
        for column,frame in enumerate(columns):
            x,y=lw+column*tw,row*rh; draw.text((x+4,y+3),f"t={frame/10:.1f}s",fill="black")
            image.paste(Image.fromarray(arrays[mode][frame]).resize((tw,th),Image.Resampling.LANCZOS),(x,y+20))
    image.save(path)


def summarize(rows):
    groups=defaultdict(lambda:defaultdict(list)); keyed={}
    for row in rows: groups[row["mode"]][row["route"]].append(row); keyed[row["sample_id"],row["mode"]]=row
    summaries={}
    for mode,routes in sorted(groups.items()):
        per_route={route:{metric:float(np.mean([row[metric] for row in values])) for metric in ("psnr_db","ssim","lpips")} for route,values in sorted(routes.items())}
        summary={"per_route":per_route,"equal_route_mean":{metric:float(np.mean([value[metric] for value in per_route.values()])) for metric in ("psnr_db","ssim","lpips")}}
        first=next(iter(routes.values()))[0]
        if mode!="repeat_current":
            comparisons={}
            own_raw=mode_name(first["source_role"],1.,False)
            for name,baseline in (("vs_repeat_current","repeat_current"),("vs_own_raw",own_raw),("vs_incumbent_raw",mode_name("incumbent",1.,False))):
                comparison={}
                for metric in ("lpips","ssim","psnr_db"):
                    differences={route:float(np.mean([row[metric]-keyed[row["sample_id"],baseline][metric] for row in values])) for route,values in sorted(routes.items())}
                    comparison[metric]={**route_bootstrap(list(differences.values()),samples=10000,seed=17),"per_route_difference":differences}
                comparison["both_quality_cis_favorable"]=comparison["lpips"]["route_bootstrap_95pct"][1]<0 and comparison["ssim"]["route_bootstrap_95pct"][0]>0
                comparisons[name]=comparison
            summary.update(source_role=first["source_role"],source_mode=first["source_mode"],alpha=first["alpha"],stationary_gate=first["stationary_gate"],comparisons=comparisons,
                           old_dev_gate_vs_repeat=comparisons["vs_repeat_current"]["both_quality_cis_favorable"])
        summaries[mode]=summary
    return summaries


def evaluate(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="" or torch.cuda.is_available(): raise RuntimeError("CPU-only execution requires CUDA_VISIBLE_DEVICES=''")
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    plan=json.loads((args.output/"plan.json").read_text())
    if str(args.source)!=plan["source_directory"]: raise ValueError("Source changed after declaration")
    if (args.output/"results.json").exists() or (args.output/"rows.jsonl").exists(): raise FileExistsError("Prior output exists; preserve it")
    for name,expected in plan["source_sha256"].items():
        if sha256(ROOT/name)!=expected: raise ValueError("Declared source changed: "+name)
    source_result=args.source/"results.json"
    if not source_result.is_file():
        print(json.dumps({"status":"waiting_for_source","missing":str(source_result)})); return
    source=json.loads(source_result.read_text())
    old,dev,identity=old_dev_inventory()
    if identity!=plan["old_dev_identity"] or set(dev)!=set(plan["sample_ids"]): raise ValueError("Old dev identity changed")
    source_ids={row["sample_id"] for row in source["plan"]["samples"]}
    if source_ids!=set(dev) or any(row["partition"]!="dev" for row in source["plan"]["samples"]): raise ValueError("Generated samples are not exact old dev")
    candidates=[name for name in source["summary"] if name.startswith("matched")]
    selected=min(candidates,key=lambda name:(source["summary"][name]["lpips"],name))
    if selected!=source["selected_by_dev_lpips"]: raise ValueError("Source matched selection violates declared raw-dev rule")
    source_modes={"incumbent":"incumbent","dev_selected_matched":selected}
    source_file_hashes={}
    for sid in dev:
        path=args.source/f"{sid}-frames.npz"
        if not path.is_file():
            print(json.dumps({"status":"waiting_for_source","missing":str(path)})); return
        source_file_hashes[path.name]=sha256(path)
    bound={"source_results_sha256":sha256(source_result),"source_plan_sha256":sha256(args.source/"plan.json"),
           "source_frame_sha256":source_file_hashes,"resolved_source_modes":source_modes,"old_dev_identity":identity,
           "declaration_sha256":sha256(args.output/"plan.json"),"resolved_utc":datetime.now(timezone.utc).isoformat()}
    write_json(args.output/"source-binding.json",bound)
    metric,metric_identity=load_metric(ROOT/".deps/miniworld")
    write_json(args.output/"metric-identity.json",{"metric":metric_identity,"sanity":metric_sanity(metric)})
    environment={"python":platform.python_version(),"platform":platform.platform(),"packages":{name:version(name) for name in ("torch","torchvision","numpy","Pillow","scipy")},
                 "device":"cpu","cuda_visible_devices":os.environ["CUDA_VISIBLE_DEVICES"],"cuda_available":torch.cuda.is_available(),"torch_threads":torch.get_num_threads(),
                 "command":shlex.join(sys.argv),"runtime_command":"docker exec -e CUDA_VISIBLE_DEVICES= -w /work fsd-miniworld-single-20261207 .venvs/depth/bin/python "+shlex.join(sys.argv)}
    write_json(args.output/"environment.json",environment)
    preview_ids={min(sid for sid in dev if dev[sid]["route"]==route) for route in {row["route"] for row in dev.values()}}
    rows,artifacts=[],[]; start=time.perf_counter()
    with (args.output/"rows.jsonl").open("x") as stream:
        for sample_index,(sid,info) in enumerate(sorted(dev.items())):
            raw_path=old/"data"/info["file"]
            if sha256(raw_path)!=info["sha256"]: raise ValueError("Raw observation identity changed")
            with np.load(raw_path,allow_pickle=False) as raw:
                observation={key:raw[key].copy() for key in ("history_timestamp_s","history_speed_timestamp_s","history_speed_mps","cutoff_timestamp_s")}
                speed=causal_speed(observation)
                current=raw["history_rgb"][-1].copy(); truth=raw["rgb"].copy()
            with np.load(args.source/f"{sid}-frames.npz",allow_pickle=False) as saved:
                if not np.array_equal(saved["truth"],truth) or not np.array_equal(current,truth[0]): raise ValueError("Truth/current source mismatch")
                generated={role:saved[mode].copy() for role,mode in source_modes.items()}
            repeat=np.repeat(current[None],9,axis=0)
            base={"sample_id":sid,"route":info["route"],"recording_day":info["recording_day"],"partition":"dev","causal_speed":speed}
            repeat_row={**base,"mode":"repeat_current",**score_prediction(metric,repeat,truth)}
            rows.append(repeat_row); stream.write(json.dumps(repeat_row,allow_nan=False)+"\n"); stream.flush()
            arrays={"truth":truth,"repeat_current":repeat,"current_rgb":current} if sid in preview_ids else None
            for role,prediction in generated.items():
                for alpha in ALPHAS:
                    for gate in (False,True):
                        begin=time.perf_counter(); result,active=postprocess(prediction,current,alpha=alpha,speed_mps=speed["speed_mps"],stationary_gate=gate); elapsed=time.perf_counter()-begin
                        name=mode_name(role,alpha,gate)
                        row={**base,"mode":name,"source_role":role,"source_mode":source_modes[role],"alpha":alpha,"stationary_gate":gate,"stationary_gate_active":active,
                             "postprocess_seconds":elapsed,**score_prediction(metric,result,truth)}
                        rows.append(row); stream.write(json.dumps(row,allow_nan=False)+"\n"); stream.flush()
                        if arrays is not None: arrays[name]=result
            if arrays is not None:
                np.savez_compressed(args.output/f"{sid}-frames.npz",**arrays); contact(args.output/f"{sid}-contact.png",arrays)
                for suffix in ("-frames.npz","-contact.png"):
                    path=args.output/(sid+suffix); artifacts.append({"sample_id":sid,"route":info["route"],"file":path.name,"sha256":sha256(path)})
            progress={"status":"running","completed_windows":sample_index+1,"total_windows":16,"completed_rows":len(rows),"elapsed_seconds":time.perf_counter()-start}
            write_json(args.output/"progress.json",progress); print(json.dumps(progress),flush=True)
    for name,expected in plan["source_sha256"].items():
        if sha256(ROOT/name)!=expected: raise RuntimeError("Source changed during run")
    if sha256(source_result)!=bound["source_results_sha256"]: raise RuntimeError("Source selection changed during run")
    for name,expected in source_file_hashes.items():
        if sha256(args.source/name)!=expected: raise RuntimeError("Source generation changed during run")
    summaries=summarize(rows); candidates=[name for name in summaries if name!="repeat_current"]
    chosen=min(candidates,key=lambda name:(summaries[name]["equal_route_mean"]["lpips"],name))
    result={"status":"complete","plan_sha256":sha256(args.output/"plan.json"),"source_binding_sha256":sha256(args.output/"source-binding.json"),
            "environment_sha256":sha256(args.output/"environment.json"),"metric_identity_sha256":sha256(args.output/"metric-identity.json"),
            "rows_sha256":sha256(args.output/"rows.jsonl"),"source_sha256":plan["source_sha256"],"windows":16,"routes":4,"rows":rows,"summaries":summaries,
            "selected_by_old_dev_lpips":chosen,"selected":summaries[chosen],"any_old_dev_gate_pass":any(summaries[name]["old_dev_gate_vs_repeat"] for name in candidates),
            "stationary_windows":sum(row["causal_speed"]["speed_mps"]<=STOP_SPEED_MPS for row in rows if row["mode"]=="repeat_current"),
            "artifacts":artifacts,"elapsed_seconds":time.perf_counter()-start,
            "interpretation":"Unadjusted descriptive CIs on four old development routes after candidate selection; even a favorable dev interval is not independent confirmation or overall project completion."}
    write_json(args.output/"results.json",result); write_json(args.output/"progress.json",{"status":"complete","completed_windows":16,"completed_rows":len(rows),"elapsed_seconds":result["elapsed_seconds"]})
    print(json.dumps({"status":"complete","selected":chosen,"selected_metrics":summaries[chosen],"any_old_dev_gate_pass":result["any_old_dev_gate_pass"]}),flush=True)


def main():
    parser=argparse.ArgumentParser(__doc__)
    group=parser.add_mutually_exclusive_group(required=True); group.add_argument("--declare",action="store_true"); group.add_argument("--evaluate",action="store_true")
    parser.add_argument("--source",type=Path,default=ROOT/"runs/miniworld-optimize-20261207/matched-pilot/dev-evaluation")
    parser.add_argument("--output",type=Path,default=ROOT/"runs/miniworld-optimize-20261207/postprocess-diagnostic")
    args=parser.parse_args(); declare(args) if args.declare else evaluate(args)


if __name__=="__main__": main()
