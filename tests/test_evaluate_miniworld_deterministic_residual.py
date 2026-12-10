"""CPU-only residual observation boundary, pending/audit gates and dev matrix."""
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

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"scripts"),str(ROOT/"source/MiniWorld"),str(ROOT/"tests")]
import torch
import evaluate_miniworld_deterministic_residual as study
import miniworld_deterministic_residual as helper
from evaluate_miniworld_lora_ablations import OBSERVED_FIELDS
from test_miniworld_deterministic_residual import Probe
from test_miniworld_image_auxiliary_training import fixture


def samples():
    return [{"sample_id":f"route{r}-sample{i}","route":f"route{r}","recording_day":f"day{r}",
             "partition":"dev","split":"val"} for r in range(4) for i in range(8)]


class Poison(dict):
    def __getitem__(self,key):
        if key not in OBSERVED_FIELDS:raise AssertionError("Future/random field was accessed: "+key)
        return super().__getitem__(key)


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_observation_allowlist_two_full_prefix_calls_no_noise_or_teacher(self):
        source,condition,prior=fixture();source.update({key:None for key in OBSERVED_FIELDS if key not in source})
        source.update(partition="dev",split="val",target_latents=torch.full_like(prior,float("nan")),
                      gaussian_noise=object(),future_pose=object(),rgb=object())
        source=Poison(source);net=Probe(context=True).eval();rng=torch.get_rng_state().clone()
        with patch.object(helper,"forward_causal_prefix",side_effect=lambda net,x,t,c:net(x,t,c)):
            result,meta=study.rollout_observed(net,source,condition,prior,device="cpu")
            self.assertEqual(len(net.calls),2);self.assertEqual(meta["model_forward_calls"],2)
            self.assertFalse(meta["gaussian_noise_used"]);self.assertFalse(meta["teacher_prefix"])
            self.assertTrue(torch.equal(result[:,:,:1],source["initial_latent"]))
            self.assertTrue(torch.equal(result[:,:,1:2],net.calls[1]["x"][:,:,1:2]))
            self.assertTrue(torch.equal(net.calls[0]["time"],torch.tensor([[0.,.5]])))
            self.assertTrue(torch.equal(net.calls[1]["time"],torch.tensor([[0.,0.,.5]])))
            self.assertTrue(all(not row["grad"] for row in net.calls));self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            for field in ("seed","condition","prior"):
                changed=Poison(dict(source));cc=condition.clone();pp=prior.clone()
                if field=="seed":changed["initial_latent"]=source["initial_latent"]+1
                elif field=="condition":cc+=1
                else:pp[:,:,2]+=1
                other,_=study.rollout_observed(net,changed,cc,pp,device="cpu")
                self.assertFalse(torch.equal(result,other))
            source["partition"]="test"
            with self.assertRaises(ValueError):study.rollout_observed(net,source,condition,prior,device="cpu")

    def test_missing_formal_weight_or_audit_can_only_report_pending(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);run=root/"deterministic-residual";run.mkdir()
            for name in ("experiment-plan.json","training/checkpoint-2048.pt"):
                path=run/name;path.parent.mkdir(exist_ok=True);path.write_text("unread while other evidence pending")
            with patch.object(study.torch,"load",side_effect=AssertionError("Pending metadata loaded weights")):
                result=study.read_candidate(run,root,{},allow_pending=True)
                self.assertEqual(result["status"],"pending_training_and_audit");self.assertFalse(result["ready_for_gpu"])
                self.assertIn("training-audit-1024-2048.json",result["missing"])
                with self.assertRaises(FileNotFoundError):study.read_candidate(run,root,{})
            with self.assertRaises(ValueError):study.read_candidate(root/"other",root,{},allow_pending=True)

    def test_training_audit_binds_actual_files_parent_and_final(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);paths={key:root/key for key in ("plan","checkpoint","parent_checkpoint","audit_code","preflight_results")}
            for key,path in paths.items():path.write_text(key)
            audit={"schema":"miniworld-deterministic-residual-training-audit-v1","status":"passed",
                "global_start_step":1024,"global_end_step":2048,"new_updates":1024,"run":str(root),
                "checkpoint_sha256":"final","parent_checkpoint_sha256":"parent",
                **{k:True for k in ("parent_and_initial_UVE_LoRA_Adam_RNG_exact","final_global_RNG_unchanged_from_initial",
                    "sample_and_task_identical_to_control","generated_prefix_records_and_preflight_verified","active_future_labels_verified")},
                **{k:False for k in ("gaussian_and_time_draws_used","gpu_used","cuda_initialized","test_images_or_predictions_read")},
                "source_sha256":{**{key:study.sha256(path) for key,path in paths.items()},"manifest":"manifest","cache_index":"cache"}}
            inv={"manifest_sha256":"manifest","cache_index_sha256":"cache"}
            with patch.object(study,"audit_bindings",return_value=paths):
                study.verify_training_audit(audit,root,root,{},dict(sha256="final"),dict(sha256="parent"),inv)
                for field in ("status","global_start_step","new_updates","checkpoint_sha256","parent_checkpoint_sha256",
                              "parent_and_initial_UVE_LoRA_Adam_RNG_exact","gaussian_and_time_draws_used"):
                    bad=copy.deepcopy(audit);bad[field]="wrong"
                    with self.subTest(field=field),self.assertRaises(ValueError):study.verify_training_audit(bad,root,root,{},dict(sha256="final"),dict(sha256="parent"),inv)
                for key in ("manifest","cache_index",*paths):
                    bad=copy.deepcopy(audit);bad["source_sha256"][key]="changed"
                    with self.subTest(binding=key),self.assertRaises(ValueError):study.verify_training_audit(bad,root,root,{},dict(sha256="final"),dict(sha256="parent"),inv)

    def matrix(self):
        cohort=samples();rows=[]
        for sample in cohort:
            for mode in (*study.REFERENCE_MAIN_MODES,study.MODE):
                row={**sample,"mode":mode,"lpips":.09 if mode==study.MODE else .12,
                    "ssim":.84 if mode==study.MODE else .80,"psnr_db":22.,"evaluated_frame_indices":list(range(1,9)),
                    **{key:sample["sample_id"]+key for key in study.INPUT_HASHES}}
                if mode==study.MODE:row.update(time=.5,model_forward_calls=2,gaussian_noise_used=False,teacher_prefix=False,
                    vae_dtype="float32",sampling_steps=None,cfg=1.,generation_seconds=1.,condition_seconds=.1,
                    prior_encode_seconds=.2,standalone_inference_seconds_including_prior_encode=1.3,model_seconds=.4,
                    decode_seconds=.6,first_four_future_ready_seconds=.8,second_four_future_interval_seconds=.2)
                rows.append(row)
        return cohort,rows

    def test_matrix_three_baseline_and_strong_bridge_route_ci_not_final_success(self):
        cohort,rows=self.matrix();summary=study.summarize(rows,cohort)
        self.assertTrue(summary["development_quality_gate"]["all_three_baselines_passed_on_dev"])
        self.assertEqual(set(summary["candidate_minus_comparisons"]),{*study.BASELINES,study.STRONG,study.BRIDGE})
        ci=summary["candidate_minus_comparisons"][study.STRONG]["lpips"]
        self.assertEqual((ci["routes"],ci["bootstrap_replicates"],ci["bootstrap_seed"]),(4,10000,17))
        self.assertAlmostEqual(ci["route_equal_mean"],-.03);self.assertFalse(summary["overall_passed"])
        self.assertFalse(summary["test_evaluated"])
        for field in ("noise","prior","teacher","time","cost","framezero","test","duplicate","weak","missing"):
            bad=copy.deepcopy(rows);row=next(r for r in bad if r["mode"]==study.MODE)
            if field=="noise":row["noise_seed"]=17
            elif field=="prior":row["prior_sha256"]="different"
            elif field=="teacher":row["teacher_prefix"]=True
            elif field=="time":row["time"]=1.
            elif field=="cost":row["standalone_inference_seconds_including_prior_encode"]=1.
            elif field=="framezero":row["evaluated_frame_indices"]=list(range(9))
            elif field=="test":row["partition"]="test"
            elif field=="duplicate":bad.append(bad[0])
            elif field=="weak":bad[0]["mode"]="image_auxiliary2048_rho0.5"
            else:bad.pop()
            with self.subTest(field=field),self.assertRaises(ValueError):study.summarize(bad,cohort)

    def test_historical_main320_excludes_weak_and_marks_old_times(self):
        cohort,rows=self.matrix();ids=[s["sample_id"] for s in cohort]
        old=[{**r,"raw_file":r["sample_id"]+r["mode"],"raw_sha256":"digest"} for r in rows if r["mode"]!=study.MODE]
        weak=[{**r,"mode":"image_auxiliary2048_rho0.5"} for r in old if r["mode"]==study.STRONG]
        reference={"lookup":{(r["sample_id"],r["mode"]):r for r in [*old,*weak]},
            "identity":{"audit":"bound"},"raw_files":[{"file":f"raw/{sid}__truth.npz","sha256":"truth"} for sid in ids]}
        result,files=study.historical_matrix(reference,ids)
        self.assertEqual((len(result),len(files)),(320,352));self.assertEqual(set(r["mode"] for r in result),set(study.REFERENCE_MAIN_MODES))
        self.assertTrue(all(r["generation_timing_is_current_run"] is False for r in result))
        self.assertTrue(all("generation_timing_is_current_run" not in r for r in old))

    def test_metadata_pending_never_initializes_or_loads_sample(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);manifest=root/"manifest.json";manifest.write_text("{}")
            argv=["evaluate","--run",str(root/"deterministic-residual"),"--data-run",str(root),
                  "--reference",str(root/"image-strong-evaluation-2048"),"--out",str(root/"evaluation"),"--metadata-only"]
            with patch.object(sys,"argv",argv),patch.object(study,"inventory",return_value={"manifest_path":str(manifest)}),\
                    patch.object(study,"newdev_ids",return_value=[s["sample_id"] for s in samples()]),\
                    patch.object(study,"read_reference",return_value={"status":"passed","ready_for_gpu":True}),\
                    patch.object(study,"setup",side_effect=AssertionError("GPU setup")),\
                    patch.object(study,"load_sample",side_effect=AssertionError("Pending metadata opened payload")):
                output=io.StringIO()
                with redirect_stdout(output):study.main()
                result=json.loads(output.getvalue());self.assertEqual(result["candidate_status"],"pending_training_and_audit")
                self.assertFalse(result["ready_for_gpu"]);self.assertFalse(result["cuda_initialized"])
                self.assertFalse((root/"evaluation").exists())


if __name__=="__main__":unittest.main()
