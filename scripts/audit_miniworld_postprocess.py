"""Independent pairing, bootstrap and frame audit for the old-dev blend grid."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"runs/miniworld-optimize-20261207/postprocess-diagnostic"
SRC=ROOT/"runs/miniworld-optimize-20261207/matched-pilot/dev-evaluation"


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mode(role,alpha,gate): return role+"_alpha"+f"{alpha:g}".replace(".","p")+"_gate"+str(int(gate))


def main():
    checks=0
    def check(value,message):
        nonlocal checks
        if not value: raise AssertionError(message)
        checks+=1
    result=json.loads((OUT/"results.json").read_text()); plan=json.loads((OUT/"plan.json").read_text())
    binding=json.loads((OUT/"source-binding.json").read_text()); source=json.loads((SRC/"results.json").read_text())
    check(result["status"]=="complete","Completed result")
    for key,name in (("plan_sha256","plan.json"),("source_binding_sha256","source-binding.json"),("environment_sha256","environment.json"),
                     ("metric_identity_sha256","metric-identity.json"),("rows_sha256","rows.jsonl")):
        check(result[key]==digest(OUT/name),"Result-bound artifact "+name)
    for name,expected in result["source_sha256"].items(): check(digest(ROOT/name)==expected==plan["source_sha256"][name],"Frozen source "+name)
    check(binding["source_results_sha256"]==digest(SRC/"results.json") and binding["source_plan_sha256"]==digest(SRC/"plan.json"),"Generated-source binding")
    check(source["plan"]==json.loads((SRC/"plan.json").read_text()),"Source plan duplicated consistently")
    for name,expected in binding["source_frame_sha256"].items(): check(digest(SRC/name)==expected,"Source NPZ identity")
    selected=min((name for name in source["summary"] if name.startswith("matched")),key=lambda name:(source["summary"][name]["lpips"],name))
    check(selected==source["selected_by_dev_lpips"]==binding["resolved_source_modes"]["dev_selected_matched"],"Only source-selected matched used")
    source_modes=binding["resolved_source_modes"]
    env=json.loads((OUT/"environment.json").read_text())
    check(env["device"]=="cpu" and env["cuda_available"] is False and env["cuda_visible_devices"]=="","CPU-only metric runtime")
    manifest_path=ROOT/"runs/miniworld-motion-20261207/data/manifest.json"
    manifest=json.loads(manifest_path.read_text()); dev={row["sample_id"]:row for row in manifest["samples"] if row["eval_partition"]=="dev"}
    check(digest(manifest_path)==plan["old_dev_identity"]["manifest_sha256"] and set(plan["sample_ids"])==set(dev) and len(dev)==16,"Old dev exact identity")
    modes={mode(role,alpha,gate) for role in source_modes for alpha in plan["alphas"] for gate in plan["stationary_gate_values"]}|{"repeat_current"}
    rows=result["rows"]; keyed={(row["sample_id"],row["mode"]):row for row in rows}
    check(len(rows)==len(keyed)==272,"Complete unique 16x17 grid")
    check(set(keyed)=={(sid,name) for sid in dev for name in modes},"All declared pairs present")
    check([json.loads(line) for line in (OUT/"rows.jsonl").read_text().splitlines()]==rows,"JSONL result consistency")
    original_metrics={(row["sample_id"],row["mode"]):row for row in source["rows"]}
    raw_max_metric_error=0.
    for row in rows:
        check(row["partition"]=="dev" and row["route"]==dev[row["sample_id"]]["route"],"Sample route/partition")
        check(row["evaluated_frame_indices"]==list(range(1,9)),"Observed frame excluded")
        speed=row["causal_speed"]
        check(speed["speed_timestamp_s"]<=speed["cutoff_timestamp_s"]+1e-6 and -.000001<=speed["speed_age_s"]<=.100001,"Past CAN provenance")
        if row["mode"]!="repeat_current":
            check(row["stationary_gate_active"]==(row["stationary_gate"] and speed["speed_mps"]<=.1),"Fixed inclusive stationary threshold")
        for metric in ("psnr_db","ssim","lpips"):
            check(np.isfinite(row[metric]) and abs(row[metric]-np.mean(row[metric+"_per_frame"]))<1e-12,"Per-frame metric average")
            if row["mode"]=="repeat_current" or (row["alpha"]==1 and row["stationary_gate"] is False):
                original=original_metrics[row["sample_id"],"repeat_current" if row["mode"]=="repeat_current" else row["source_mode"]]
                error=abs(row[metric]-original[metric]); raw_max_metric_error=max(raw_max_metric_error,error)
                check(error<1e-7,"Unmodified prediction metrics match source evaluation")
            if row.get("stationary_gate_active",False): check(row[metric]==keyed[row["sample_id"],"repeat_current"][metric],"Stationary gate equals repeat score")
    for name,summary in result["summaries"].items():
        grouped=defaultdict(list)
        for row in rows:
            if row["mode"]==name: grouped[row["route"]].append(row)
        for metric in ("psnr_db","ssim","lpips"):
            means={route:float(np.mean([row[metric] for row in values])) for route,values in sorted(grouped.items())}
            check(abs(np.mean(list(means.values()))-summary["equal_route_mean"][metric])<1e-12,"Equal-route mean")
            for route,value in means.items(): check(abs(summary["per_route"][route][metric]-value)<1e-12,"Per-route metric")
        if name=="repeat_current": continue
        baselines={"vs_repeat_current":"repeat_current","vs_own_raw":mode(summary["source_role"],1.,False),"vs_incumbent_raw":mode("incumbent",1.,False)}
        for comparison,baseline in baselines.items():
            calculated={}
            for metric in ("lpips","ssim","psnr_db"):
                diffs=np.array([np.mean([row[metric]-keyed[row["sample_id"],baseline][metric] for row in values]) for _,values in sorted(grouped.items())])
                rng=np.random.default_rng(17); draws=rng.integers(0,len(diffs),size=(10000,len(diffs)))
                ci=np.quantile(diffs[draws].mean(1),[.025,.975],method="linear")
                reported=summary["comparisons"][comparison][metric]
                check(abs(diffs.mean()-reported["route_equal_mean"])<1e-12 and np.allclose(ci,reported["route_bootstrap_95pct"],rtol=0,atol=1e-12),"Independent paired route bootstrap")
                calculated[metric]=ci
            favorable=calculated["lpips"][1]<0 and calculated["ssim"][0]>0
            check(favorable==summary["comparisons"][comparison]["both_quality_cis_favorable"],"Strict two-metric CI criterion")
        check(summary["old_dev_gate_vs_repeat"]==summary["comparisons"]["vs_repeat_current"]["both_quality_cis_favorable"],"No mean-only gate")
    best=min((name for name in result["summaries"] if name!="repeat_current"),key=lambda name:(result["summaries"][name]["equal_route_mean"]["lpips"],name))
    check(best==result["selected_by_old_dev_lpips"],"Predeclared postprocess selection")
    preview_ids={min(sid for sid in dev if dev[sid]["route"]==route) for route in {row["route"] for row in dev.values()}}
    check({row["sample_id"] for row in result["artifacts"]}==preview_ids,"Fixed preview membership")
    for item in result["artifacts"]: check(digest(OUT/item["file"])==item["sha256"],"Preview hash")
    for sid in sorted(preview_ids):
        raw_path=ROOT/"runs/miniworld-motion-20261207/data"/dev[sid]["file"]
        check(digest(raw_path)==dev[sid]["sha256"],"Source raw hash")
        with np.load(raw_path,allow_pickle=False) as raw,np.load(SRC/f"{sid}-frames.npz",allow_pickle=False) as generated,np.load(OUT/f"{sid}-frames.npz",allow_pickle=False) as saved:
            current=raw["history_rgb"][-1]
            check(np.array_equal(current,saved["current_rgb"]) and np.array_equal(raw["rgb"],saved["truth"]),"True observed input and scoring target")
            repeat=np.repeat(current[None],9,axis=0); check(np.array_equal(saved["repeat_current"],repeat),"Repeat exact")
            speed=float(raw["history_speed_mps"][-1])
            for role,source_mode in source_modes.items():
                for alpha in plan["alphas"]:
                    for gate in plan["stationary_gate_values"]:
                        expected=repeat if gate and speed<=.1 else np.rint(alpha*generated[source_mode].astype(np.float64)+(1-alpha)*current[None]).clip(0,255).astype(np.uint8)
                        name=mode(role,alpha,gate)
                        check(np.array_equal(expected,saved[name]),"Exact declared blend/gate pixel formula")
    tests=subprocess.run([sys.executable,str(ROOT/"tests/test_miniworld_postprocess.py")],capture_output=True,text=True)
    check(tests.returncode==0 and "Ran 7 tests" in tests.stderr and "OK" in tests.stderr,"Seven postprocessing tests")
    audit={"status":"passed","checks":checks,"unit_tests":7,"max_raw_metric_difference":raw_max_metric_error,
           "audit_source_sha256":digest(__file__),"results_sha256":digest(OUT/"results.json"),
           "scope":"All 272 old-dev rows, source bindings, seed exclusion, past CAN, stationary gate, exact raw-score preservation, per-route metrics and independent paired bootstrap; four fixed previews match original observed pixels and exact blend formula; seven unit tests.",
           "command":"docker exec -e CUDA_VISIBLE_DEVICES= -w /work fsd-miniworld-single-20261207 .venvs/depth/bin/python scripts/audit_miniworld_postprocess.py",
           "unit_test_output":tests.stdout+tests.stderr}
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2)+"\n"); print(json.dumps(audit))


if __name__=="__main__": main()
