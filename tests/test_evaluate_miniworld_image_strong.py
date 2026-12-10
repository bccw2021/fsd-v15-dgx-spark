"""CPU contracts for paired continuation provenance and newdev-only inference."""
from __future__ import annotations
from contextlib import ExitStack, redirect_stderr
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import numpy as np
import torch
import evaluate_miniworld_image_strong as evaluate
from evaluate_miniworld_lora_ablations import OBSERVED_FIELDS
from evaluate_miniworld_prior_bridge import PAIRED_HASHES


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


def cohort():
    return [{"sample_id":f"r{r}-w{w}","route":f"route{r}","recording_day":f"dev-day{r}",
             "partition":"dev","split":"val"} for r in range(4) for w in range(8)]


def pair_fixture(root):
    bridge=root/"bridge";auxiliary=root/"auxiliary"
    (bridge/"training").mkdir(parents=True);(auxiliary/"training").mkdir(parents=True)
    base=root/"base.pt";base.write_bytes(b"base")
    vae=root/"vae.pt";vae.write_bytes(b"vae")
    warm_path=root/"warm500.pt";warm_path.write_bytes(b"audited warm checkpoint")
    reference={"parent":{"path":str(warm_path),"sha256":evaluate.sha256(warm_path)},"metric":{"name":"LPIPS","device":"cpu"}}
    sidecar=root/"priors";index={"status":"complete","identity":{"training":"fixed1024"}}
    index["identity_sha256"]=evaluate.canonical_hash(index["identity"]);write_json(sidecar/"index.json",index)
    config={"schema":"miniworld-static-prior-bridge-lora-v1","loss_kind":"bridge","rho":.5,"seed":17,"windows":1024,
        "task_policy":"alternating","units_per_meter":.01,"updates":4096,"checkpoints":[1024,2048,4096],
        "lora_rank":8,"lora_alpha":8.,"loss":"flow","flow":"fixed path","parameter_groups":{"uve":{"lr":1e-4}},
        "code_sha256":{"old.py":"frozen"},"warm_start":dict(reference["parent"]),
        "static_prior_cache":{"directory":str(sidecar),"index_sha256":evaluate.sha256(sidecar/"index.json"),
                              "identity_sha256":index["identity_sha256"]}}
    write_json(bridge/"experiment-plan.json",{"config":config})
    parent={"config":config,"step":1024,"parent_step":500,"resume_start_step":0,
        "plan_sha256":evaluate.sha256(bridge/"experiment-plan.json"),"lora_configuration":{"rank":8},
        "adapter":{"a":torch.tensor([.2])},"lora":{"l":torch.tensor([.3]),"_extra_state":{"rank":8}},
        "optimizer":{"state":{0:{"step":torch.tensor(1024.),"exp_avg":torch.tensor([.1]),"exp_avg_sq":torch.tensor([.01])}},
                     "param_groups":[{"params":[0],"lr":1e-4}]},
        "torch_rng_state":torch.tensor([1,2],dtype=torch.uint8),"cuda_rng_state":torch.tensor([3,4],dtype=torch.uint8),
        "python_rng_state":(3,(1,2,3),None),"numpy_rng_state":{"keys":[5,6],"position":7}}
    torch.save(parent,bridge/"training/checkpoint-1024.pt")
    parent_candidate={"path":str((bridge/"training/checkpoint-1024.pt").resolve()),
        "sha256":evaluate.sha256(bridge/"training/checkpoint-1024.pt"),"step":1024,
        "training_provenance":{"training_recording_days":["train-day"]},"lora_configuration":{"rank":8}}
    aux_config=copy.deepcopy(config)
    aux_config.update(schema="miniworld-bridge-image-strong-v1",loss_kind="image_strong",loss="flow+images",
        continuation_global_step=1024,experiment_selection={"path":str(root/"decision.json")},code_sha256={"old.py":"frozen","new.py":"auxiliary"},
        warm_start={"path":parent_candidate["path"],"sha256":parent_candidate["sha256"],
            "training_provenance":parent_candidate["training_provenance"],"parent_lora_configuration":{"rank":8},
            "parameters":"UVE adapter AND attention LoRA","optimizer":"inherit step1024 Adam exactly, paired with flow-only continuation",
            "rng":"restore parent's Python/NumPy/Torch CPU/CUDA states after all model initialization"},
        auxiliary={"rgb_weight":.5,"perceptual_weight":1.,"vae_sha256":evaluate.sha256(vae),
            "clean_estimate":"x_hat = x_t + rho*s*predicted_v_t",
            "decoder":"Frozen original FP32 Wan weights/scale and FP32 differentiable decoding; autocast disabled",
            "perceptual":{**reference["metric"],"device":"cuda","training_compute":"FP32 forward with gradients to input only"}})
    write_json(auxiliary/"experiment-plan.json",{"config":aux_config})
    initial=copy.deepcopy(parent);initial.update(config=aux_config,parent_step=1024,resume_start_step=1024,
        plan_sha256=evaluate.sha256(auxiliary/"experiment-plan.json"))
    torch.save(initial,auxiliary/"training/initialization.pt")
    torch.save({"step":0},bridge/"training/initialization.pt")
    ids=[f"train-{i:04d}" for i in range(1024)]
    inv={"data_rows":{sid:{"eval_partition":"train","recording_day":"train-day"} for sid in ids}}
    inv["data_rows"].update({s["sample_id"]:{**s,"eval_partition":"dev"} for s in cohort()})
    inv["data_rows"]["sealed"]={"eval_partition":"test","recording_day":"test-day"}
    for run,cfg,mode in ((bridge,config,"bridge"),(auxiliary,aux_config,"image_strong")):
        state=copy.deepcopy(parent);state.update(config=cfg,step=2048,resume_start_step=1024)
        state["optimizer"]["state"][0]["step"]=torch.tensor(2048.)
        torch.save(state,run/"training/checkpoint-2048.pt")
        rows=[]
        for step in range(1024,2048):
            row={"step":step+1,"sample_id":evaluate.sample_order(ids,step,17),"context_tasks":[step%2],
                "noise_seed":18+step,"loss_kind":mode,"rho":.5,"loss":.1,"gradient_norm":.2}
            if mode=="image_strong":
                row.update(loss=.28,flow_loss=.08,rgb_loss=.2,perceptual_loss=.1,time=.3,rgb_weight=.5,perceptual_weight=1.,
                    image_weight=1.,current_slot=step%2+1,raw_frame_indices=list(range(1+4*(step%2),5+4*(step%2))))
            rows.append(row)
        (run/"training/steps-1024-2048.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
        write_json(run/"training/report-1024-2048.json",{"config":cfg,"completed_step":2048,"resume_start_step":1024,
            "initialization_sha256":evaluate.sha256(run/"training/initialization.pt"),
            "checkpoints":[{"step":2048,"sha256":evaluate.sha256(run/"training/checkpoint-2048.pt")}]})
    return inv,reference,base,vae


class PairTests(unittest.TestCase):
    def validate(self,root,fixture,**kwargs):
        inv,reference,base,vae=fixture
        def candidate(path,step,run,inventory,held_out,expected):
            self.assertIn("test-day",held_out)
            return {"path":str(Path(path).resolve()),"step":step,"sha256":evaluate.sha256(path),
                "training_provenance":{"training_recording_days":["train-day"]},"lora_configuration":{"rank":8}}
        with patch.object(evaluate,"BASE",base),patch.object(evaluate,"VAE",vae),\
                patch.object(evaluate,"BRIDGE_TRAIN_SOURCES",("old.py",)),\
                patch.object(evaluate,"AUXILIARY_TRAIN_SOURCES",("old.py","new.py")),\
                patch.object(evaluate,"weight_decision",return_value={"path":str(root/"decision.json")}),\
                patch.object(evaluate,"verify_code"),patch.object(evaluate,"validate_candidate",side_effect=candidate):
            return evaluate.validate_pair(root/"bridge",root/"auxiliary",inv,reference,**kwargs)

    def test_same_parent_full_adam_rng_and_1024_controlled_updates_pass(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);fixture=pair_fixture(root)
            candidates,states,proof=self.validate(root,fixture)
            self.assertEqual(set(candidates),set(evaluate.ARMS));self.assertTrue(proof["ready_for_gpu"])
            self.assertEqual(set(proof["initial_component_sha256"]),set(evaluate.INITIAL_KEYS))
            self.assertEqual(proof["bridge"]["global_steps"],[1024,2047]);self.assertEqual(proof["image_strong"]["updates"],1024)

    def test_pending_metadata_is_explicit_and_gpu_validation_rejects(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);fixture=pair_fixture(root)
            (root/"auxiliary/training/checkpoint-2048.pt").unlink()
            _,_,proof=self.validate(root,fixture,allow_pending=True)
            self.assertEqual(proof["status"],"pending_auxiliary2048");self.assertFalse(proof["ready_for_gpu"])
            with self.assertRaises(FileNotFoundError):self.validate(root,fixture)

    def test_each_weight_optimizer_and_rng_initialization_mismatch_is_rejected(self):
        for key in evaluate.INITIAL_KEYS:
            with self.subTest(key=key),tempfile.TemporaryDirectory() as folder:
                root=Path(folder);fixture=pair_fixture(root);path=root/"auxiliary/training/initialization.pt"
                state=torch.load(path,weights_only=True)
                if key=="adapter":state[key]["a"]+=1
                elif key=="lora":state[key]["l"]+=1
                elif key=="optimizer":state[key]["state"][0]["exp_avg"]+=1
                elif key.endswith("rng_state") and isinstance(state[key],torch.Tensor):state[key][0]+=1
                elif key=="python_rng_state":state[key]=(3,(1,2,4),None)
                else:state[key]["keys"][0]+=1
                torch.save(state,path)
                with self.assertRaisesRegex(ValueError,"initialization differs"):self.validate(root,fixture)

    def test_configuration_allowlist_does_not_allow_hyperparameter_data_or_source_changes(self):
        for kind in ("lr","rho","warm_parent","source","perceptual_weight","precision"):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as folder:
                root=Path(folder);fixture=pair_fixture(root);path=root/"auxiliary/experiment-plan.json"
                plan=json.loads(path.read_text());cfg=plan["config"]
                if kind=="lr":cfg["parameter_groups"]["uve"]["lr"]*=2
                elif kind=="rho":cfg["rho"]=.25
                elif kind=="warm_parent":cfg["warm_start"]["sha256"]="wrong"
                elif kind=="source":cfg["code_sha256"]["old.py"]="modified"
                elif kind=="perceptual_weight":cfg["auxiliary"]["perceptual_weight"]=.2
                else:cfg["auxiliary"]["decoder"]="BF16"
                write_json(path,plan)
                with self.assertRaises(ValueError):self.validate(root,fixture)

    def test_global_sample_task_noise_and_active_rgb_intervals_are_verified(self):
        for key,value in (("step",1024),("sample_id","dev"),("context_tasks",[1]),("noise_seed",1043),
                          ("raw_frame_indices",[0,1,2,3]),("flow_loss",float("nan")),("time",.9)):
            with self.subTest(key=key),tempfile.TemporaryDirectory() as folder:
                root=Path(folder);fixture=pair_fixture(root);path=root/"auxiliary/training/steps-1024-2048.jsonl"
                rows=[json.loads(x) for x in path.read_text().splitlines()];rows[0][key]=value
                path.write_text("".join(json.dumps(r)+"\n" for r in rows))
                with self.assertRaises(ValueError):self.validate(root,fixture)

    def test_control_resume_boundary_and_report_binding_are_checked(self):
        for kind in ("resume","report","sidecar"):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as folder:
                root=Path(folder);fixture=pair_fixture(root)
                if kind=="resume":
                    path=root/"bridge/training/checkpoint-2048.pt";state=torch.load(path,weights_only=True)
                    state["resume_start_step"]=0;torch.save(state,path)
                elif kind=="report":
                    path=root/"bridge/training/report-1024-2048.json";report=json.loads(path.read_text())
                    report["checkpoints"][0]["sha256"]="wrong";write_json(path,report)
                else:(root/"priors/index.json").write_text("{}")
                with self.assertRaises((ValueError,KeyError)):self.validate(root,fixture)


class InferenceTests(unittest.TestCase):
    def test_predict_gets_observations_only_and_each_arm_pays_full_prior_cost(self):
        sample={k:object() for k in OBSERVED_FIELDS}
        sample.update(sample_id="dev",partition="dev",split="val",target_latents=object(),rgb=object(),future_rgb=object())
        cond,noise,prior=object(),object(),object();calls=[];rows=[]
        def predict(source,c,n,p):
            self.assertEqual(set(source),set(OBSERVED_FIELDS));self.assertIs(c,cond);self.assertIs(n,noise);self.assertIs(p,prior)
            return None,None,{"generation_seconds":1.}
        prepare=lambda s:(cond,noise,prior,{"prior_encode_seconds":.3,"condition_seconds":.02})
        evaluate.run_pair([sample],prepare=prepare,install=calls.append,predict=predict,record=lambda *v:rows.append(v[-1]))
        self.assertEqual(calls,list(evaluate.ARMS));self.assertEqual([r["standalone_inference_seconds_including_prior_encode"] for r in rows],[1.32,1.32])
        sample["partition"]="test"
        with self.assertRaises(ValueError):evaluate.run_pair([sample],prepare=prepare,install=calls.append,predict=predict,record=lambda *v:None)

    def test_route_paired_summary_and_input_timing_contracts(self):
        samples=cohort();rows=[];modes=(*evaluate.WARM_MODES,*(f"{arm}2048_rho0.5" for arm in evaluate.ARMS))
        for sample in samples:
            for mode in modes:
                row={**sample,"mode":mode,"evaluated_frame_indices":list(range(1,9)),"lpips":.2 if mode.startswith("image_strong") else .3,
                    "ssim":.9,"psnr_db":20.,**{k:sample["sample_id"]+k for k in PAIRED_HASHES}}
                if mode not in evaluate.WARM_MODES:
                    row.update(sampling_steps=8,cfg=1.,vae_dtype="float32",start_noise_time=.5,prior_encode_seconds=.3,
                        condition_seconds=.02,generation_seconds=1.,standalone_inference_seconds_including_prior_encode=1.32)
                rows.append(row)
        result=evaluate.summarize(rows,samples)
        delta=result["paired_differences"]["image_strong2048_rho0.5"]["bridge2048_rho0.5"]["lpips"]
        self.assertEqual(len(delta["per_route"]),4);self.assertTrue(all(abs(x+.1)<1e-12 for x in delta["per_route"].values()))
        self.assertEqual((result["bootstrap_draws"],result["bootstrap_seed"]),(10000,17))
        self.assertFalse(result["overall_passed"]);self.assertFalse(result["test_evaluated"])
        with self.assertRaises(ValueError):evaluate.summarize(rows[:-1],samples)
        for key,value in (("standalone_inference_seconds_including_prior_encode",1.17),("noise_sha256","wrong"),("sampling_steps",4)):
            changed=copy.deepcopy(rows);changed[-1][key]=value
            with self.assertRaises(ValueError):evaluate.summarize(changed,samples)

    def test_parser_rejects_test_and_unplanned_step(self):
        p=evaluate.parser();args=["--bridge-run","/tmp/b","--strong-run","/tmp/a","--data-run","/tmp/d",
            "--warm-reference","/tmp/w","--weak-reference","/tmp/weak","--out","/tmp/o"]
        self.assertEqual(p.parse_args(args).step,2048);self.assertTrue(p.parse_args(args+["--metadata-only"]).metadata_only)
        with redirect_stderr(io.StringIO()):
            for extra in (["--step","1024"],["--partition","test"]):
                with self.assertRaises(SystemExit):p.parse_args(args+extra)


class WeakHistoricalTests(unittest.TestCase):
    def test_missing_passed_audit_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            write_json(root/"audit.json",{"schema":"miniworld-image-auxiliary-development-audit-v1",
                "status":"failed","windows":32,"rows":320})
            with self.assertRaises(ValueError):evaluate.read_weak_reference(root,{},[],{})

    def test_weak_comparison_is_separate_history_and_route_paired(self):
        current=[{**s,"mode":"image_strong2048_rho0.5","lpips":.1,"ssim":.8,"psnr_db":25.} for s in cohort()]
        old=[{**s,"mode":"image_auxiliary2048_rho0.5","lpips":.12,"ssim":.79,"psnr_db":24.} for s in cohort()]
        result=evaluate.historical_weak_comparison(current,{"rows":old})
        self.assertTrue(result["not_part_of_frozen_baseline_matrix"])
        self.assertTrue(result["historical_timing_not_compared"])
        self.assertEqual(len(current),32)
        self.assertAlmostEqual(result["paired_differences"]["lpips"]["route_equal_mean"],-.02)
        with self.assertRaises(ValueError):evaluate.historical_weak_comparison(current[:-1],{"rows":old})
        old[0]["route"]="changed"
        with self.assertRaises(ValueError):evaluate.historical_weak_comparison(current,{"rows":old})

if __name__=="__main__":unittest.main(verbosity=2)

