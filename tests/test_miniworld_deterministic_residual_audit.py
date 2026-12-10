"""CPU contracts only: synthetic records are never represented as a real audit."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_miniworld_deterministic_residual_training import (
    KIND, STATE_KEYS, PREFLIGHT_SOURCES, TRAIN_SOURCES, REQUIRED, readiness,
    verify_config, verify_rows, verify_selection, verify_optimizer, equal_tree)
from audit_miniworld_lora_common import Checks, digest
from preflight_miniworld_deterministic_residual import state_digest
from miniworld_runtime import ROOT


def row_fixture():
    ids=[f"synthetic-{i:04d}" for i in range(1024)]
    order=np.random.default_rng(np.random.SeedSequence([17,1])).permutation(1024)
    rows=[];controls=[];data={sid:{"eval_partition":"train"} for sid in ids}
    for i in range(1024):
        task=i%2;slot=task+1
        common={"step":1025+i,"sample_id":ids[int(order[i])],"context_tasks":[task]}
        rows.append({**common,"loss_kind":KIND,"prediction_kind":KIND,"time":.5,
            "current_slot":slot,"rgb_weight":.5,"perceptual_weight":1.,
            "raw_frame_indices":list(range(1+4*task,5+4*task)),"teacher_prefix":False,
            "gaussian_noise_used":False,"generated_prefix_detached":True,"image_supervision_enabled":True,
            "model_forward_calls":slot,"generated_prefix_latents":task,
            "seed_source":"independent observed latent; static-prior slot0 ignored",
            "loss":1.5,"latent_velocity_loss":1.,"rgb_loss":.4,"perceptual_loss":.3,
            "image_loss_weighted":.5,"gradient_norm":3.,"elapsed_seconds":i+1.,
            "generated_min":-2.,"generated_max":3.,"decoded_min":-1.1,"decoded_max":1.2,
            "decoded_saturated_fraction":.01})
        controls.append(common)
    return rows,controls,ids,data


class ResidualAuditTests(unittest.TestCase):
    def test_missing_final_artifacts_never_yield_passed_or_write_audit(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);result=readiness(root)
            self.assertEqual(result["status"],"pending_training_artifacts")
            self.assertFalse(result["audit_passed"]);self.assertFalse(result["cuda_initialized"])
            for name in REQUIRED:
                p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.touch()
            self.assertEqual(readiness(root)["status"],"ready_for_cpu_audit")
            self.assertFalse(readiness(root)["audit_passed"])
            self.assertFalse((root/"training-audit-1024-2048.json").exists())

    def test_complete1024_sequence_and_preclip_norm_over_one_is_valid(self):
        args=row_fixture();check=Checks();verify_rows(*args,check)
        self.assertGreater(check.count,20000)

    def test_sequence_objective_prefix_label_and_finite_corruptions_rejected(self):
        base=row_fixture()
        changes={"noise_seed":1042,"s":.5,"time":.49,"teacher_prefix":True,
            "gaussian_noise_used":True,"generated_prefix_detached":False,"model_forward_calls":1,
            "generated_prefix_latents":0,"raw_frame_indices":[1,2,3,4],"latent_velocity_loss":float("nan"),
            "decoded_max":float("inf"),"decoded_saturated_fraction":1.1,"image_loss_weighted":.2,
            "loss":3.,"gradient_norm":float("nan"),"elapsed_seconds":.1}
        for key,value in changes.items():
            args=copy.deepcopy(base);args[0][1][key]=value
            with self.subTest(key=key),self.assertRaises(AssertionError):verify_rows(*args,Checks())
        for mode in ("missing","reordered","nontrain"):
            args=copy.deepcopy(base)
            if mode=="missing":args[0].pop()
            elif mode=="reordered":args[0][0],args[0][1]=args[0][1],args[0][0]
            else:args[3][args[0][0]["sample_id"]]["eval_partition"]="dev"
            with self.subTest(mode=mode),self.assertRaises(AssertionError):verify_rows(*args,Checks())

    def test_fixed_configuration_and_no_hidden_flow_fields(self):
        control={"shared":"bound","gradient_clip":1.,"task_policy":"alternating","seed":17,
            "updates":4096,"checkpoints":[1024,2048,4096],"rho":.5,"flow":"old"}
        c={k:v for k,v in control.items() if k not in ("rho","flow")}
        c.update(schema="miniworld-deterministic-residual-training-v1",loss_kind=KIND,
            continuation_global_step=1024,updates=2048,checkpoints=[2048],new_updates=1024,
            time_distribution="Fixed time .5; no time draw or Gaussian draw",
            code_sha256={name:"bound" for name in TRAIN_SOURCES},residual={"time":.5,
                "velocity_weight":1.,"rgb_weight":.5,"perceptual_weight":1.,"prediction":"G=P+.5*v",
                "gaussian_noise_used":False,"teacher_prefix":False,
                "prefix":"Generated slot1 detached for slot2 in both DiT and VAE from the first update",
                "decoder":"Frozen original FP32 Wan weights and scale; FP32 differentiable active decode"})
        verify_config(c,control,Checks())
        for key,value in (("rho",.5),("auxiliary",{}),("updates",4096),("new_updates",2048),
                          ("gradient_clip",2.),("shared","changed"),("checkpoints",[1024,2048])):
            bad=copy.deepcopy(c);bad[key]=value
            with self.subTest(key=key),self.assertRaises(AssertionError):verify_config(bad,control,Checks())

    def selection_fixture(self,root):
        ids=[f"synthetic-{i:04d}" for i in range(1024)]
        order=np.random.default_rng(np.random.SeedSequence([17,1])).permutation(1024)
        chosen=[ids[int(order[i])] for i in range(2)]
        parent={k:torch.tensor([i]) for i,k in enumerate(STATE_KEYS)}
        config={"manifest_sha256":"m","cache_index_sha256":"c","static_prior_cache":{"identity":"p"},
            "base_sha256":"b","warm_start":{"sha256":"parent"},
            "residual":{"vae_sha256":"v","perceptual":{"name":"metric"}}}
        contract={k:config[k] for k in ("manifest_sha256","cache_index_sha256","static_prior_cache","base_sha256")}
        contract.update(vae_sha256="v",kind=KIND,time=.5,rgb_weight=.5,perceptual_weight=1.,perceptual={"name":"metric"})
        plan={"schema":"miniworld-deterministic-residual-preflight-plan-v1","data_run":str(root),
            "training_windows":1024,**{k:v for k,v in contract.items() if k in config or k=="vae_sha256"},
            "objective":{k:contract[k] for k in ("kind","time","rgb_weight","perceptual_weight","perceptual")},
            "parent":{"sha256":"parent"},"code_sha256":{n:digest(ROOT/n) for n in PREFLIGHT_SOURCES},
            "steps":[{"global_step":1024+i,"current_slot":i+1,"sample_id":chosen[i]} for i in range(2)]}
        initial={"actual_equals_parent":True,"state_sha256":{k:state_digest(v) for k,v in parent.items()}}
        rows=[]
        for i in range(2):
            rows.append({**plan["steps"][i],"loss_kind":KIND,"time":.5,"rgb_weight":.5,"perceptual_weight":1.,
                "teacher_prefix":False,"gaussian_noise_used":False,"actual_generated_prefix_detached":True,
                "dit_and_vae_prefix_equal":True,"flow_parity_applicable":False,"generated_identity_max_abs_error":0,
                "frozen_parameters_unchanged":True,"actual_forward_grad_modes":[True] if i==0 else [False,True],
                "forward_seconds":1.,"backward_seconds":1.,"instrumented_step_seconds":2.,
                "peak_cuda_allocated_bytes":100.,"peak_cuda_reserved_bytes":200.,
                "uve":{"all_gradients_finite":True,"gradient_l1":1.},"lora":{"all_gradients_finite":True,"gradient_l1":1.},
                "trainable_before_sha256":{"uve":"before","lora":"before"},
                "trainable_after_sha256":{"uve":"after","lora":"after"}})
        result={"schema":"miniworld-deterministic-residual-preflight-v1","status":"passed","training_only":True,
            "no_checkpoint_saved":True,"flow_parity_applicable":False,"frozen_all_parameters_buffers_scale_unchanged":True,
            "frozen_before_sha256":"frozen","frozen_after_sha256":"frozen","rows":rows}
        def save():
            pre=root/"deterministic-residual-preflight";pre.mkdir(exist_ok=True)
            for name,value in (("plan.json",plan),("initialization.json",initial)):(pre/name).write_text(json.dumps(value))
            result.update(plan_sha256=digest(pre/"plan.json"),initialization_sha256=digest(pre/"initialization.json"))
            (pre/"results.json").write_text(json.dumps(result))
            evidence={f"deterministic-residual-preflight/{name}":digest(pre/name) for name in ("plan.json","results.json")}
            decision={"schema":"miniworld-deterministic-residual-decision-v1","status":"selected_for_training",
                "test_evaluated":False,"overall_passed":False,"run":"deterministic-residual","global_update_interval":[1024,2048],
                "time":.5,"rgb_weight":.5,"perceptual_weight":1.,"selection":"synthetic fixture; not preregistered", "evidence":evidence}
            path=root/"deterministic-residual-decision.json";path.write_text(json.dumps(decision))
            selection={"status":"ready","path":str(path),"sha256":digest(path),"selection":decision["selection"],
                "evidence_sha256":evidence,"preflight_contract":contract,"preflight_parent_sha256":"parent",
                "preflight_initialization_sha256":digest(pre/"initialization.json"),
                "preflight_state_sha256":initial["state_sha256"],"preflight_sample_ids":chosen}
            return selection
        return config,parent,ids,plan,result,initial,save

    def test_decision_preflight_bound_to_source_data_objective_parent_and_two_tasks(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);config,parent,ids,plan,result,initial,save=self.selection_fixture(root)
            selection=save();verified=verify_selection(selection,root,config,parent,ids,Checks())
            self.assertEqual(set(verified),{"selection_decision","preflight_plan","preflight_results","preflight_initialization"})
            self.assertFalse(torch.cuda.is_initialized())

    def test_preflight_semantic_drift_rejected_even_when_file_hashes_are_rebound(self):
        for corruption in ("teacher","prefix","gradmode","draw","parent","rng","metric","source","sample","finite","no_update"):
            with self.subTest(corruption=corruption),tempfile.TemporaryDirectory() as folder:
                root=Path(folder);config,parent,ids,plan,result,initial,save=self.selection_fixture(root)
                if corruption=="teacher":result["rows"][1]["teacher_prefix"]=True
                elif corruption=="prefix":result["rows"][1]["dit_and_vae_prefix_equal"]=False
                elif corruption=="gradmode":result["rows"][1]["actual_forward_grad_modes"]=[True,True]
                elif corruption=="draw":result["rows"][0]["gaussian_noise_used"]=True
                elif corruption=="parent":plan["parent"]["sha256"]="other"
                elif corruption=="rng":initial["state_sha256"]["torch_rng_state"]="other"
                elif corruption=="metric":plan["objective"]["perceptual"]={"name":"other"}
                elif corruption=="source":plan["code_sha256"].pop(next(iter(plan["code_sha256"])))
                elif corruption=="sample":plan["steps"][0]["sample_id"]="other"
                elif corruption=="finite":result["rows"][0]["uve"]["gradient_l1"]=float("nan")
                else:result["rows"][0]["trainable_after_sha256"]["lora"]="before"
                selection=save()
                with self.assertRaises(AssertionError):verify_selection(selection,root,config,parent,ids,Checks())

    def test118_adam_moments_and_exact_rng_boundary(self):
        params=[torch.nn.Parameter(torch.ones(2)) for _ in range(118)]
        optimizer=torch.optim.AdamW([{"params":params[:6]},{"params":params[6:]}])
        for p in params:p.grad=torch.ones_like(p)
        optimizer.step();state=optimizer.state_dict();groups=copy.deepcopy(state["param_groups"])
        for value in state["state"].values():value["step"]=torch.tensor(2048.)
        verify_optimizer(state,groups,params,2048,Checks())
        state["state"][117]["step"]=torch.tensor(1024.)
        with self.assertRaises(AssertionError):verify_optimizer(state,groups,params,2048,Checks())
        rng={"cpu":torch.tensor([1,2],dtype=torch.uint8),"cuda":[torch.tensor([3],dtype=torch.uint8)]}
        equal_tree(rng,copy.deepcopy(rng),Checks(),"rng")
        other=copy.deepcopy(rng);other["cuda"][0][0]=4
        with self.assertRaises(AssertionError):equal_tree(rng,other,Checks(),"rng")


if __name__=="__main__":
    torch.set_num_threads(2);unittest.main(verbosity=2)
