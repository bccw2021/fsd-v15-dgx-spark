"""CPU-only trainer contract tests; decision files below are temporary fixtures."""
from __future__ import annotations

import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
import train_miniworld_deterministic_residual as runner
from test_miniworld_image_auxiliary_runner import ToyLoRA, same


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class ResidualRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def evidence(self, root):
        """Synthetic structural fixtures; never claim that these ran on a GPU."""
        ids = ["first-train", "second-train"]
        parent = {key: {"fixture": key} for key in (
            "adapter", "lora", "optimizer", "torch_rng_state", "cuda_rng_state", "python_rng_state", "numpy_rng_state")}
        identity = {"fixture_metric": True}
        config = {"manifest_sha256": "manifest", "cache_index_sha256": "cache",
            "static_prior_cache": {"identity_sha256": "prior"}, "base_sha256": "base",
            "warm_start": {"sha256":"parent"}, "auxiliary": {}, "rho": .5, "flow": "OLD GAUSSIAN FLOW",
            "time_distribution": "OLD RANDOM TIME", "training_tasks": "OLD TEACHER PREFIX"}
        tasks = [{"global_step":step,"sample_id":sid,"current_slot":step%2+1,"gaussian_noise_used":False}
                 for step,sid in zip((1024,1025),ids)]
        plan = {"schema":"miniworld-deterministic-residual-preflight-plan-v1", "data_run":str(root),
            "training_windows":1024,"parent":{"sha256":"parent"},"steps":tasks,
            "code_sha256": {name:runner.sha256(ROOT/name) for name in runner.PREFLIGHT_SOURCES},
            **{key:config[key] for key in ("manifest_sha256","cache_index_sha256","static_prior_cache","base_sha256")},
            "vae_sha256":runner.sha256(runner.VAE),
            "objective":{"kind":runner.LOSS_KIND,"time":.5,"rgb_weight":.5,"perceptual_weight":1.,"perceptual":identity}}
        folder=root/"deterministic-residual-preflight";write(folder/"plan.json",plan)
        initialization={"actual_equals_parent":True,"state_sha256":{k:runner.state_digest(v) for k,v in parent.items()}}
        write(folder/"initialization.json",initialization)
        rows=[]
        for task in tasks:
            rows.append({**task,"loss_kind":runner.LOSS_KIND,"time":.5,"rgb_weight":.5,"perceptual_weight":1.,
                "teacher_prefix":False,"actual_generated_prefix_detached":True,"dit_and_vae_prefix_equal":True,
                "flow_parity_applicable":False,"actual_forward_grad_modes":[True] if task["current_slot"]==1 else [False,True],
                "generated_identity_max_abs_error":0.,"frozen_parameters_unchanged":True,
                "forward_seconds":1.,"backward_seconds":1.,"instrumented_step_seconds":2.,
                "peak_cuda_allocated_bytes":100,"peak_cuda_reserved_bytes":100,
                "uve":{"all_gradients_finite":True,"gradient_l1":1.},"lora":{"all_gradients_finite":True,"gradient_l1":1.},
                "trainable_before_sha256":{"uve":"before","lora":"before"},"trainable_after_sha256":{"uve":"after","lora":"after"}})
        result={"schema":"miniworld-deterministic-residual-preflight-v1","status":"passed","training_only":True,
            "no_checkpoint_saved":True,"frozen_all_parameters_buffers_scale_unchanged":True,
            "frozen_before_sha256":"frozen","frozen_after_sha256":"frozen","flow_parity_applicable":False,
            "plan_sha256":runner.sha256(folder/"plan.json"),"initialization_sha256":runner.sha256(folder/"initialization.json"),"rows":rows}
        write(folder/"results.json",result)
        decision={"schema":"miniworld-deterministic-residual-decision-v1","status":"selected_for_training",
            "test_evaluated":False,"overall_passed":False,"run":"deterministic-residual","global_update_interval":[1024,2048],
            "time":.5,"rgb_weight":.5,"perceptual_weight":1.,"selection":"synthetic unit fixture, not preregistered",
            "evidence":{f"deterministic-residual-preflight/{name}":runner.sha256(folder/name) for name in ("plan.json","results.json")}}
        write(root/"deterministic-residual-decision.json",decision)
        return config,ids,parent,identity,plan,result,decision

    def rebind(self,root,plan,result,decision):
        folder=root/"deterministic-residual-preflight";write(folder/"plan.json",plan)
        result["plan_sha256"]=runner.sha256(folder/"plan.json");write(folder/"results.json",result)
        decision["evidence"]={f"deterministic-residual-preflight/{name}":runner.sha256(folder/name) for name in ("plan.json","results.json")}
        write(root/"deterministic-residual-decision.json",decision)

    def test_missing_decision_is_pending_metadata_and_formal_entry_refuses_before_cuda(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);self.assertEqual(runner.decision_for(root,allow_pending=True)["status"],"pending_decision_and_gpu_preflight")
            args=SimpleNamespace(run=root/"deterministic-residual",data_run=root,parent=root/"parent.pt",
                prior_cache=root/"priors",metadata_only=True,resume=None,until_step=2048)
            cfg={"warm_start":{"sha256":"parent"},"auxiliary":{},"rho":.5,"flow":"old"}
            output=io.StringIO()
            with patch.object(runner,"parser") as parser,patch.object(runner,"load_metric",return_value=(None,{})), \
                 patch.object(runner,"data_access",return_value=({},lambda sid:self.fail("Payload read"))), \
                 patch.object(runner,"ancestry_config",side_effect=lambda *a:(copy.deepcopy(cfg),["train"],{},{})), \
                 patch.object(runner,"setup",side_effect=AssertionError("CUDA setup before gate")),redirect_stdout(output):
                parser.return_value.parse_args.return_value=args;runner.main()
                args.metadata_only=False
                with self.assertRaises(FileNotFoundError):runner.main()
            result=json.loads(output.getvalue())
            self.assertEqual(result["training_readiness"],"pending_decision_and_gpu_preflight")
            self.assertFalse(result["cuda_initialized"]);self.assertFalse(args.run.exists())

    def test_ready_gate_binds_sources_two_real_tasks_objective_and_initialization(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);_,_,_,_,plan,result,decision=self.evidence(root)
            self.assertEqual(runner.decision_for(root)["status"],"ready")
            for change in ("source_set","weight","teacher","no_grad","missing_step","zero_gpu","zero_grad","no_update","frozen"):
                p,r,d=copy.deepcopy((plan,result,decision))
                if change=="source_set":p["code_sha256"].pop(next(iter(p["code_sha256"])))
                elif change=="weight":r["rows"][0]["rgb_weight"]=.05
                elif change=="teacher":r["rows"][1]["teacher_prefix"]=True
                elif change=="no_grad":r["rows"][1]["actual_forward_grad_modes"]=[True,True]
                elif change=="missing_step":r["rows"].pop()
                elif change=="zero_gpu":r["rows"][0]["peak_cuda_allocated_bytes"]=0
                elif change=="zero_grad":r["rows"][0]["uve"]["gradient_l1"]=0
                elif change=="no_update":r["rows"][0]["trainable_after_sha256"]["lora"]="before"
                else:r["frozen_after_sha256"]="changed"
                self.rebind(root,p,r,d)
                with self.subTest(change=change),self.assertRaises(ValueError):runner.decision_for(root)
            self.rebind(root,plan,result,decision)
            (root/"deterministic-residual-preflight/initialization.json").write_text("changed")
            with self.assertRaises(ValueError):runner.decision_for(root)

    def test_config_is_new_deterministic_objective_and_matches_preflight_parent_data_metric(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);base,ids,parent,identity,plan,result,decision=self.evidence(root)
            args=SimpleNamespace(run=root/"deterministic-residual",data_run=root,metadata_only=False)
            with patch.object(runner,"ancestry_config",side_effect=lambda *a:(copy.deepcopy(base),ids,parent,{})), \
                 patch.object(runner,"sample_order",side_effect=lambda ids,step,seed:ids[step-1024]):
                config,_,_,_=runner.config_for(args,{},identity)
                self.assertFalse({"flow","rho","auxiliary"}&set(config))
                self.assertEqual((config["loss_kind"],config["updates"],config["checkpoints"]),(runner.LOSS_KIND,2048,[2048]))
                self.assertFalse(config["residual"]["gaussian_noise_used"]);self.assertFalse(config["residual"]["teacher_prefix"])
                self.assertEqual((config["residual"]["velocity_weight"],config["residual"]["rgb_weight"],config["residual"]["perceptual_weight"]),(1.,.5,1.))
                self.assertIn("Generated slot1",config["residual"]["prefix"])
                self.assertIn("no time draw",config["time_distribution"])
                self.assertIn("own generated detached",config["training_tasks"])
                self.assertEqual(set(config["code_sha256"]),set(runner.SOURCES))
                for change in ("prior","parent","metric","source_data","task","state"):
                    p,r,d=copy.deepcopy((plan,result,decision))
                    if change=="prior":p["static_prior_cache"]={"identity_sha256":"wrong"}
                    elif change=="parent":p["parent"]["sha256"]="wrong"
                    elif change=="metric":p["objective"]["perceptual"]={"wrong":True}
                    elif change=="source_data":p["manifest_sha256"]="wrong"
                    elif change=="task":p["steps"][0]["sample_id"]="wrong";r["rows"][0]["sample_id"]="wrong"
                    else:parent["adapter"]["fixture"]="changed"
                    self.rebind(root,p,r,d)
                    with self.subTest(change=change),self.assertRaises(ValueError):runner.config_for(args,{},identity)
                args.run=root/"wrong-run"
                with self.assertRaises(ValueError):runner.config_for(args,{},identity)

    def test_only_initial1024_to_final2048_schedule_and_exact_resume(self):
        config={"updates":2048,"checkpoints":[2048]};lc={"rank":8,"alpha":8.}
        self.assertEqual(runner.continuation_schedule(config,2048,1024),2048)
        for start in (0,1023,1025,1500,2048):
            with self.subTest(start=start),self.assertRaises(ValueError):runner.continuation_schedule(config,2048,start)
        state={"config":config,"plan_sha256":"plan","lora_configuration":lc,"lora":{"_extra_state":lc},
            "parent_step":1024,"resume_start_step":1024,"step":1024,"optimizer":{"state":{0:{"step":torch.tensor(1024.)}}}}
        runner.validate_residual_resume(state,config,"plan",lc)
        for change in ("plan","lora","optimizer","boundary","complete"):
            s=copy.deepcopy(state)
            if change=="plan":s["plan_sha256"]="other"
            elif change=="lora":s["lora"]["_extra_state"]={"rank":2}
            elif change=="optimizer":s["optimizer"]["state"][0]["step"]=torch.tensor(0.)
            elif change=="boundary":s["resume_start_step"]=0
            else:s["step"]=2048;s["optimizer"]["state"][0]["step"]=torch.tensor(2048.)
            with self.subTest(change=change),self.assertRaises(ValueError):runner.validate_residual_resume(s,config,"plan",lc)

    def test_adam_and_all_rng_inheritance_preserves_next_update(self):
        torch.manual_seed(17);np.random.seed(17);random.seed(17)
        uve,lora=torch.nn.Linear(2,2),ToyLoRA(2,2);optimizer=runner.optimizer_for(uve,lora)
        def update(u,l,o):
            o.zero_grad(set_to_none=True);(u(torch.ones(1,2))+l(torch.ones(1,2))).square().mean().backward();o.step()
        update(uve,lora,optimizer)
        for v in optimizer.state.values():v["step"]=torch.tensor(1024.)
        with patch("torch.cuda.get_rng_state",return_value=torch.tensor([17],dtype=torch.uint8)):
            parent=copy.deepcopy({"adapter":uve.state_dict(),"lora":lora.state_dict(),"lora_configuration":lora.configuration(),
                "optimizer":optimizer.state_dict(),**runner.capture_rng()})
        expected=(torch.rand(3),random.random(),np.random.random())
        other_uve,other_lora=torch.nn.Linear(2,2),ToyLoRA(2,2);other_optimizer=runner.optimizer_for(other_uve,other_lora)
        with patch("torch.cuda.set_rng_state") as restore:runner.inherit_parent(other_uve,other_lora,other_optimizer,parent)
        self.assertTrue(same((torch.rand(3),random.random(),np.random.random()),expected))
        self.assertTrue(torch.equal(restore.call_args.args[0],parent["cuda_rng_state"]))
        for old,new in ((uve.state_dict(),other_uve.state_dict()),(lora.state_dict(),other_lora.state_dict()),(optimizer.state_dict(),other_optimizer.state_dict())):
            self.assertEqual(runner.state_digest(old),runner.state_digest(new))
        update(uve,lora,optimizer);update(other_uve,other_lora,other_optimizer)
        self.assertTrue(same(uve.state_dict(),other_uve.state_dict()));self.assertTrue(same(lora.state_dict(),other_lora.state_dict()))
        self.assertTrue(same(optimizer.state_dict(),other_optimizer.state_dict()))
        self.assertTrue(all(int(v["step"])==1025 for v in other_optimizer.state.values()))

    def test_source_snapshot_is_exact_and_immutable(self):
        name="scripts/train_miniworld_deterministic_residual.py"
        config={"code_sha256":{name:runner.sha256(ROOT/name)}}
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp);runner.snapshot_sources(run,config);runner.snapshot_sources(run,config)
            target=run/"provenance/source-snapshot"/name
            self.assertEqual(runner.sha256(target),config["code_sha256"][name])
            target.write_text("tampered fixture")
            with self.assertRaises(ValueError):runner.snapshot_sources(run,config)
        self.assertFalse(torch.cuda.is_initialized())


if __name__=="__main__":unittest.main(verbosity=2)
