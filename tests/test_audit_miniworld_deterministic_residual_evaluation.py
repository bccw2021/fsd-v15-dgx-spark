"""CPU positive/negative contracts for the independent residual dev auditor."""
from __future__ import annotations
import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"scripts"),str(ROOT/"source/MiniWorld"),str(ROOT/"tests")]
import torch
import audit_miniworld_deterministic_residual_evaluation as audit
import evaluate_miniworld_deterministic_residual as evaluator
from audit_miniworld_lora_common import Checks
import test_evaluate_miniworld_deterministic_residual as evaluator_tests


def timing_row():
    return {"generation_seconds":1.1,"model_seconds":.4,"decode_seconds":.6,
        "decode_chunk_seconds":[.35,.25],"first_four_future_ready_seconds":.8,
        "full_eight_future_ready_seconds":1.05,"second_four_future_interval_seconds":.25,
        "prior_encode_seconds":.2,"condition_seconds":.1,"standalone_inference_seconds_including_prior_encode":1.4,
        "peak_cuda_allocated_bytes":2048,"timing_schedule":"Both full-prefix DiT forwards finish before streaming VAE2+1 decode; first-ready includes both forwards"}


class AuditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_actual_observations_exclude_noise_and_labels_and_equal_audited_reference(self):
        seed=np.zeros((1,48,1,16,28),np.float32);prior=np.zeros((1,48,3,16,28),np.float32)
        cond=np.zeros((1,3,1105,16,28),np.float32);cond[:,:,1104:]=1
        rgb=np.zeros((256,448,3),np.uint8)
        actual=dict(condition=cond,initial_latent=seed,observed_rgb=rgb)
        previous={**actual,"gaussian_noise":np.ones_like(prior)}
        sample={"rgb":torch.from_numpy(np.repeat(rgb[None],9,axis=0)),"initial_latent":torch.from_numpy(seed),
                "uve_features":torch.zeros(4,384,16,28)}
        hashes=audit.validate_observations(actual,previous,prior,prior,sample,Checks())
        self.assertEqual(set(hashes),set(evaluator.INPUT_HASHES));self.assertNotIn("noise_sha256",hashes)
        for change in ("noise","label","seed","condition","rgb","prior","dtype","latest"):
            a={k:v.copy() for k,v in actual.items()};p=prior.copy();s=dict(sample)
            if change=="noise":a["gaussian_noise"]=np.zeros_like(prior)
            elif change=="label":a["target_latents"]=prior
            elif change=="seed":a["initial_latent"]+=1
            elif change=="condition":a["condition"][:,:,0]+=1
            elif change=="rgb":a["observed_rgb"]+=1
            elif change=="prior":p[:,:,2]+=1
            elif change=="dtype":a["condition"]=a["condition"].astype(np.float64)
            else:s["uve_features"]=torch.ones(4,384,16,28)
            with self.subTest(change=change),self.assertRaises(AssertionError):audit.validate_observations(a,previous,p,prior,s,Checks())

    def test_timing_includes_both_forwards_full_prior_and_two_decode_chunks(self):
        row=timing_row();audit.validate_timing(row,Checks())
        for change in ("early","cost","sum","chunks","negative","memory","schedule"):
            bad=copy.deepcopy(row)
            if change=="early":bad["first_four_future_ready_seconds"]=.2
            elif change=="cost":bad["standalone_inference_seconds_including_prior_encode"]=1.1
            elif change=="sum":bad["decode_seconds"]=.5
            elif change=="chunks":bad["decode_chunk_seconds"]=bad["decode_chunk_seconds"][:1]
            elif change=="negative":bad["model_seconds"]=-.1
            elif change=="memory":bad["peak_cuda_allocated_bytes"]=0
            else:bad["timing_schedule"]="first-ready excludes second forward"
            with self.subTest(change=change),self.assertRaises(AssertionError):audit.validate_timing(bad,Checks())

    def test_new_row_generated_prefix_no_gaussian_fp32_and_full_prior_contract(self):
        hashes={key:key for key in evaluator.INPUT_HASHES};provenance={"causal_speed":{"speed_mps":2.}}
        record={"sha256":"input","gaussian_noise_used":False};prior={"sha256":"prior","prior_encode_seconds":.2}
        row={**timing_row(),**hashes,"prediction_kind":"deterministic_static_prior_residual","time":.5,
            "current_slot":2,"model_forward_calls":2,"generated_prefix_latents":1,"generated_prefix_detached":True,
            "teacher_prefix":False,"gaussian_noise_used":False,"seed_source":"independent observed latent; static-prior slot0 ignored",
            "vae_dtype":"float32","sampling_steps":None,"cfg":1.,"condition_shape":[1,3,1105,16,28],"condition_dtype":"torch.float32",
            "condition_metadata":{"speed_mps":2.,"units_per_meter":.01,"query_offsets_s":[i/10 for i in range(9)],"feature_mode":"correct"},
            "input_file_sha256":"input","prior_file_sha256":"prior"}
        audit.validate_new_row(row,hashes,provenance,record,prior,Checks())
        for change in ("noise_seed","teacher_prefix","model_forward_calls","vae_dtype","observed_seed_sha256","prior_encode_seconds"):
            bad=copy.deepcopy(row);bad[change]={"noise_seed":17,"teacher_prefix":True,"model_forward_calls":3,
                "vae_dtype":"bfloat16","observed_seed_sha256":"wrong","prior_encode_seconds":.1}[change]
            with self.subTest(change=change),self.assertRaises(AssertionError):audit.validate_new_row(bad,hashes,provenance,record,prior,Checks())

    def test_independent_route_recompute_matches_evaluator_without_weak_matrix(self):
        samples,rows=evaluator_tests.EvaluationTests().matrix();ids=[r["sample_id"] for r in samples];data={r["sample_id"]:r for r in samples}
        for row in rows:
            index=int(row["route"][-1]);row["lpips"]+=index*.003;row["ssim"]-=index*.002
            if row["mode"]==audit.MODE:row["lpips"]+=index*.001
        result=audit.recompute_summary(rows,ids,data,Checks());expected=evaluator.summarize(rows,samples)
        for key,value in result.items():audit.compare_tree(value,expected[key],Checks())
        self.assertEqual(set(result["candidate_minus_comparisons"]),{*audit.BASELINES,audit.STRONG,audit.BRIDGE})
        self.assertTrue(result["development_quality_gate"]["all_three_baselines_passed_on_dev"])
        ci=result["candidate_minus_comparisons"][audit.STRONG]["lpips"]
        self.assertEqual((ci["routes"],ci["bootstrap_replicates"],ci["bootstrap_seed"]),(4,10000,17))
        for change in ("duplicate","weak","missing"):
            bad=copy.deepcopy(rows)
            if change=="duplicate":bad.append(bad[0])
            elif change=="weak":bad[0]["mode"]="image_auxiliary2048_rho0.5"
            else:bad.pop()
            with self.subTest(change=change),self.assertRaises(AssertionError):audit.recompute_summary(bad,ids,data,Checks())

    def test_training_audit_binds_actual_final_parent_and_all_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);run=root/"deterministic-residual";parent=root/"prior-bridge-bridge/training/checkpoint-1024.pt"
            fixed={"plan":run/"experiment-plan.json","log":run/"training/steps-1024-2048.jsonl","report":run/"training/report-1024-2048.json",
                "initialization":run/"training/initialization.pt","init_identity":run/"training/initialization-identity.json",
                "checkpoint":run/"training/checkpoint-2048.pt","parent_checkpoint":parent,"control_checkpoint":parent.parent/"checkpoint-2048.pt",
                "control_log":parent.parent/"steps-1024-2048.jsonl","manifest":root/"data/manifest.json","cache_index":root/"cache/index.json",
                "prior_audit":root/"static-prior-train/audit.json","selection_decision":root/"deterministic-residual-decision.json",
                "preflight_plan":root/"deterministic-residual-preflight/plan.json","preflight_results":root/"deterministic-residual-preflight/results.json",
                "preflight_initialization":root/"deterministic-residual-preflight/initialization.json",
                "audit_code":root/"scripts/audit_miniworld_deterministic_residual_training.py","audit_common":root/"scripts/audit_miniworld_lora_common.py",
                "state_audit_helper":root/"scripts/audit_miniworld_image_strong_training.py"}
            for key,path in fixed.items():path.parent.mkdir(parents=True,exist_ok=True);path.write_text(key)
            config={"schema":"miniworld-deterministic-residual-training-v1","loss_kind":"deterministic_static_prior_residual",
                "residual":{"time":.5,"rgb_weight":.5,"perceptual_weight":1.},"experiment_selection":{"status":"ready"},
                "code_sha256":{},"static_prior_cache":{"directory":str(root/"static-prior-train")}}
            fixed["plan"].write_text(json.dumps({"config":config}));fixed["init_identity"].write_text(json.dumps({"actual_equals_parent":True,"state_sha256":{"adapter":"x"}}))
            p={"path":str(parent),"sha256":audit.digest(parent)};candidate={"path":str(fixed["checkpoint"]),"sha256":audit.digest(fixed["checkpoint"]),"step":2048}
            proof={"schema":"miniworld-deterministic-residual-training-audit-v1","status":"passed","global_start_step":1024,
                "global_end_step":2048,"new_updates":1024,"run":str(run),"checkpoint_sha256":candidate["sha256"],"parent_checkpoint_sha256":p["sha256"],
                "source_sha256":{k:audit.digest(v) for k,v in fixed.items()},
                **{k:True for k in ("parent_and_initial_UVE_LoRA_Adam_RNG_exact","final_global_RNG_unchanged_from_initial",
                    "sample_and_task_identical_to_control","generated_prefix_records_and_preflight_verified","active_future_labels_verified")},
                **{k:False for k in ("gaussian_and_time_draws_used","gpu_used","cuda_initialized","test_images_or_predictions_read")}}
            proof_path=run/"training-audit-1024-2048.json";proof_path.write_text(json.dumps(proof))
            plan={"candidate":candidate,"parent":p,"initial_component_sha256":{"adapter":"x"},
                "training_audit":{"path":str(proof_path),"sha256":audit.digest(proof_path),"schema":proof["schema"]}}
            reference={"training_provenance":{"parent":p}}
            with patch.object(audit,"ROOT",root):
                result=audit.bind_residual_training(plan,reference,root,Checks());self.assertEqual(result["checkpoint_sha256"],candidate["sha256"])
                for key in fixed:
                    path=fixed[key];before=path.read_bytes();path.write_bytes(before+b" ")
                    with self.subTest(changed=key),self.assertRaises((AssertionError,json.JSONDecodeError)):
                        audit.bind_residual_training(plan,reference,root,Checks())
                    path.write_bytes(before)

    def test_pending_metadata_never_writes_audit_or_opens_gpu(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/"not-generated";capture=io.StringIO()
            with redirect_stdout(capture):result=audit.audit(out,metadata_only=True)
            self.assertEqual(result["status"],"pending_evaluation");self.assertFalse(result["audit_written"])
            self.assertFalse(result["cuda_initialized"]);self.assertFalse(out.exists())
            with self.assertRaises(FileNotFoundError):audit.audit(out)


if __name__=="__main__":unittest.main()
