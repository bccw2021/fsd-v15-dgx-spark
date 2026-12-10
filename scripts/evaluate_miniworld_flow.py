"""Fixed Farneback + short constant-flow extrapolation on old dev only."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from evaluate_miniworld_expanded import score_prediction
from measure_miniworld_perceptual import load_metric, metric_sanity
from miniworld_flow_prior import CV_DEPS, FARNEBACK, estimate_backward_flow, extrapolate_flow, load_cv2
from miniworld_runtime import ROOT, sha256, write_json
from run_miniworld_motion import inventory, load_samples


GAINS = (0., .25, .5, 1.)
SOURCE_FILES = ("scripts/evaluate_miniworld_flow.py", "scripts/miniworld_flow_prior.py",
                "tests/test_miniworld_flow_prior.py", "scripts/evaluate_miniworld_expanded.py",
                "scripts/measure_miniworld_perceptual.py", "scripts/run_miniworld_motion.py",
                "scripts/miniworld_runtime.py")


def mode_name(gain):
    return "flow_" + f"{gain:g}".replace(".", "p")


def make_contact(path, arrays):
    columns = (0, 1, 2, 4, 6, 8)
    modes = ("truth",) + tuple(mode_name(gain) for gain in GAINS)
    tile_w, tile_h, label_w, row_h = 224, 128, 100, 149
    canvas = Image.new("RGB", (label_w+tile_w*len(columns), row_h*len(modes)), "white")
    draw = ImageDraw.Draw(canvas)
    for row, mode in enumerate(modes):
        draw.text((5,row*row_h+23), mode, fill="black")
        for col, frame in enumerate(columns):
            x,y=label_w+col*tile_w,row*row_h
            draw.text((x+4,y+3),f"t={frame/10:.1f}s",fill="black")
            canvas.paste(Image.fromarray(arrays[mode][frame]).resize((tile_w,tile_h),Image.Resampling.LANCZOS),(x,y+20))
    canvas.save(path)


def aggregate(rows):
    summaries=[]
    for gain in GAINS:
        selected=[row for row in rows if row["time_gain"]==gain]
        routes=defaultdict(list)
        for row in selected: routes[row["route"]].append(row)
        keys=("psnr_db","ssim","lpips","future_valid_fraction","flow_estimate_seconds","renderer_seconds","cpu_estimate_plus_renderer_seconds")
        per_route={route:{key:float(np.mean([row[key] for row in values])) for key in keys} for route,values in sorted(routes.items())}
        summaries.append({"time_gain":gain,"mode":mode_name(gain),"windows":len(selected),"routes":len(routes),
                          "equal_route_mean":{key:float(np.mean([row[key] for row in per_route.values()])) for key in keys},"per_route":per_route})
    return summaries


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("--source-run",type=Path,default=ROOT/"runs/miniworld-motion-20261207")
    parser.add_argument("--output",type=Path,default=ROOT/"runs/miniworld-optimize-20261207/flow-diagnostic")
    args=parser.parse_args()
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="" or torch.cuda.is_available():
        raise RuntimeError("Explicit CUDA_VISIBLE_DEVICES='' required for CPU-only diagnostic")
    cv2=load_cv2()
    inv=inventory(args.source_run)
    dev={sid:row for sid,row in inv["data_rows"].items() if row["eval_partition"]=="dev"}
    routes=sorted({row["route"] for row in dev.values()})
    if len(dev)!=16 or len(routes)!=4: raise ValueError("Expected old 16-window/four-route dev")
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/"plan.json").exists(): raise FileExistsError("Plan already exists; preserve completed or partial run")
    source_hashes={name:sha256(ROOT/name) for name in SOURCE_FILES}
    wheel=CV_DEPS/"wheels/opencv_python_headless-4.12.0.88-cp37-abi3-manylinux2014_aarch64.manylinux_2_17_aarch64.whl"
    wheel_identity={"path":str(wheel),"sha256":sha256(wheel),"package_version":version("opencv-python-headless"),"cv2_version":cv2.__version__,
                    "target":str(CV_DEPS),"dependencies_installed":False,
                    "download_command":".venvs/depth/bin/python -m pip download --only-binary=:all: --no-deps --dest /work/.deps/miniworld-cv/wheels opencv-python-headless==4.12.0.88",
                    "install_command":".venvs/depth/bin/python -m pip install --no-deps --no-index --target /work/.deps/miniworld-cv "+str(wheel)}
    command=shlex.join(sys.argv)
    plan={"status":"predeclared","created_utc":datetime.now(timezone.utc).isoformat(),"source_run":str(args.source_run),
          "input_partition":"old motion dev only; not independent test","sample_ids":sorted(dev),"route_names":routes,
          "windows":16,"routes":4,"source_manifest_sha256":inv["manifest_sha256"],"source_cache_index_sha256":inv["cache_index_sha256"],
          "source_sha256":source_hashes,"command":command,
          "runtime_command":"docker exec -e CUDA_VISIBLE_DEVICES= -w /work fsd-miniworld-single-20261207 .venvs/depth/bin/python "+command,
          "time_gains":list(GAINS),"future_frames":8,"fps":10.,"farneback_parameters":FARNEBACK,"opencv":wheel_identity,
          "motion_source":"Current-to-previous backward Farneback flow from history_rgb[-1] and [-2] only. All four history timestamps checked. Last RGB must equal observed seed.",
          "extrapolation":"cv2.remap(current, pixel_grid + backward_flow * (query_dt / measured_last_history_interval) * gain), linear interpolation; copy current where source outside image.",
          "limitation":"Local Eulerian constant-flow approximation; no future disocclusion, acceleration, rotation/depth change or illumination knowledge.",
          "selection":"Minimum equal-route old-dev LPIPS; lower gain exact tie. Zero eligible. This is development calibration, not independent generalization.",
          "metrics":"Existing unchanged score_prediction: LPIPS-SqueezeNet 0.1.4, RGB SSIM Gaussian11 sigma1.5, PSNR; frame indices 1..8 only.",
          "preview_policy":"Fixed lexicographically first sample ID per route, chosen before scoring. All gains, truth, raw remaps, validity and past flow saved.",
          "timing":"CPU past flow estimate + nine-frame remap assembly, separately timed; excludes disk load, metrics, encoding and model work. Estimate computed once per sample and attributed to each candidate."}
    write_json(args.output/"plan.json",plan)
    write_json(args.output/"opencv-installation.json",wheel_identity)
    environment={"python":platform.python_version(),"platform":platform.platform(),"machine":platform.machine(),
                 "packages":{name:version(name) for name in ("torch","torchvision","numpy","Pillow","scipy","opencv-python-headless")},
                 "device":"cpu","cuda_visible_devices":os.environ["CUDA_VISIBLE_DEVICES"],"cuda_available":torch.cuda.is_available(),
                 "torch_threads":torch.get_num_threads(),"torch_interop_threads":torch.get_num_interop_threads(),
                 "opencv_threads":cv2.getNumThreads(),"opencv_opencl_enabled":cv2.ocl.useOpenCL(),"cv2_binary":cv2.__file__,
                 "cv2_build_information":cv2.getBuildInformation(),"executable":sys.executable,"command":command}
    write_json(args.output/"environment.json",environment)
    previous=json.loads((ROOT/"runs/miniworld-optimize-20261207/geometry-diagnostic/environment.json").read_text())
    if any(previous["packages"][name]!=environment["packages"][name] for name in previous["packages"]):
        raise RuntimeError("Original torch/numpy/scipy/PIL environment changed")
    test=subprocess.run([sys.executable,str(ROOT/"tests/test_miniworld_flow_prior.py")],capture_output=True,text=True)
    write_json(args.output/"validation.json",{"command":test.args,"exit_code":test.returncode,"output":test.stdout+test.stderr,
                                            "test_sha256":sha256(ROOT/"tests/test_miniworld_flow_prior.py")})
    if test.returncode: raise RuntimeError("CPU flow tests failed")
    samples=load_samples(args.source_run,inv,{"dev"})
    for sample in samples:
        raw_path=args.source_run/"data"/dev[sample["sample_id"]]["file"]
        if sha256(raw_path)!=dev[sample["sample_id"]]["sha256"]: raise ValueError("Raw history NPZ hash mismatch")
        with np.load(raw_path,allow_pickle=False) as raw:
            sample["history_rgb"]=raw["history_rgb"].copy()
        if not np.array_equal(sample["history_rgb"][-1],sample["rgb"][0].numpy()): raise ValueError("Historical current RGB and label seed differ")
    metric,identity=load_metric(ROOT/".deps/miniworld")
    write_json(args.output/"metric-identity.json",{"metric":identity,"sanity":metric_sanity(metric)})
    preview_ids={min(sample["sample_id"] for sample in samples if sample["route"]==route) for route in routes}
    rows,artifacts=[],[]; start=time.perf_counter()
    with (args.output/"rows.jsonl").open("x") as stream:
        for sample_index,sample in enumerate(samples):
            truth=sample["rgb"].numpy()
            begin=time.perf_counter(); observation=estimate_backward_flow(sample); estimate_seconds=time.perf_counter()-begin
            arrays={"truth":truth,"backward_flow_px":observation["backward_flow_px"]} if sample["sample_id"] in preview_ids else None
            for gain in GAINS:
                begin=time.perf_counter(); out=extrapolate_flow(observation,time_gain=gain); render_seconds=time.perf_counter()-begin
                row={"sample_id":sample["sample_id"],"route":sample["route"],"recording_day":sample["recording_day"],"partition":"dev",
                     "time_gain":gain,"mode":mode_name(gain),**score_prediction(metric,out["frames"],truth),
                     "future_valid_fraction":float(out["valid"][1:].mean()),"flow_estimate_seconds":estimate_seconds,"renderer_seconds":render_seconds,
                     "cpu_estimate_plus_renderer_seconds":estimate_seconds+render_seconds,"flow_metadata":out["metadata"]}
                rows.append(row); stream.write(json.dumps(row,allow_nan=False)+"\n"); stream.flush()
                if arrays is not None:
                    name=mode_name(gain); arrays[name]=out["frames"]; arrays[name+"_raw"]=out["raw"]; arrays[name+"_valid"]=out["valid"]
            if arrays is not None:
                stem=sample["sample_id"]
                np.savez_compressed(args.output/f"{stem}-frames.npz",**arrays)
                make_contact(args.output/f"{stem}-contact.png",arrays)
                for suffix in ("-frames.npz","-contact.png"):
                    path=args.output/(stem+suffix); artifacts.append({"sample_id":stem,"route":sample["route"],"file":path.name,"sha256":sha256(path)})
            progress={"status":"running","completed_windows":sample_index+1,"total_windows":16,"completed_rows":len(rows),"elapsed_seconds":time.perf_counter()-start}
            write_json(args.output/"progress.json",progress); print(json.dumps(progress),flush=True)
    if source_hashes!={name:sha256(ROOT/name) for name in SOURCE_FILES}: raise RuntimeError("Source changed during calibration")
    summaries=aggregate(rows); selected=min(summaries,key=lambda row:(row["equal_route_mean"]["lpips"],row["time_gain"]))
    result={"status":"complete","completed_utc":datetime.now(timezone.utc).isoformat(),"plan_sha256":sha256(args.output/"plan.json"),"source_sha256":source_hashes,
            "environment_sha256":sha256(args.output/"environment.json"),"metric_identity_sha256":sha256(args.output/"metric-identity.json"),
            "rows_sha256":sha256(args.output/"rows.jsonl"),"opencv_installation_sha256":sha256(args.output/"opencv-installation.json"),
            "windows":16,"routes":4,"rows":rows,"summaries":summaries,"selected_time_gain":selected["time_gain"],
            "selected_dev_equal_route_mean":selected["equal_route_mean"],"artifacts":artifacts,"elapsed_seconds":time.perf_counter()-start,
            "interpretation":"Old development calibration only. No new dev or test read. Past optical-flow baseline, not MiniWorld trained-system achievement."}
    write_json(args.output/"metrics.json",result); write_json(args.output/"progress.json",{"status":"complete","completed_windows":16,"completed_rows":len(rows),"elapsed_seconds":result["elapsed_seconds"]})
    print(json.dumps({"status":"complete","summaries":summaries,"selected_time_gain":selected["time_gain"]}),flush=True)


if __name__=="__main__": main()
