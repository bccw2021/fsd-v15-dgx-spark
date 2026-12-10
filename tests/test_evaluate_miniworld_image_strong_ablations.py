"""CPU controls for warm bridge ablations; no weights, GPU, or test data."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"scripts"),str(ROOT/"source/MiniWorld")]
import numpy as np
import torch
import evaluate_miniworld_image_strong_ablations as evaluate


class ObservationOnly(dict):
    def __getitem__(self,key):
        if key in {"rgb","target_latents","future_rgb","future_xy_m","poses","timestamp_s"}:
            raise AssertionError("Future label was read: "+key)
        return super().__getitem__(key)


def observed(sid="a",day="2018-01-01",speed=20.):
    return ObservationOnly(sample_id=sid,route=f"car|{day}--10-00-00",recording_day=day,partition="dev",split="val",
        initial_latent=torch.zeros(1,48,1,2,3),intrinsic=torch.tensor([[40.,0.,24.],[0.,40.,16.],[0.,0.,1.]]),
        uve_features=torch.randn(4,384,2,3,generator=torch.Generator().manual_seed(17)),
        history_timestamp_s=torch.tensor([1.,1.1,1.2,1.3],dtype=torch.float64),
        history_speed_timestamp_s=torch.tensor([.98,1.08,1.18,1.28],dtype=torch.float64),
        history_speed_mps=torch.full((4,),speed),cutoff_timestamp_s=1.3,
        rgb=object(),target_latents=object(),future_rgb=object(),future_xy_m=object(),poses=object())


def cohort():
    return [{"sample_id":f"r{r}-w{w}","route":f"route{r}","recording_day":f"dev-day{r}",
             "partition":"dev","split":"val"} for r in range(4) for w in range(8)]


def rows_fixture():
    samples=cohort();correct=evaluate.CANDIDATES[0];rows=[]
    for sample in samples:
        hashes={k:sample["sample_id"]+"-"+k for k in evaluate.PAIRED_HASHES}
        modes=(*evaluate.WARM_MODES,correct,*(correct+"__"+a for a in evaluate.ARMS))
        for mode in modes:
            row={**sample,**hashes,"mode":mode,"noise_seed":17,"evaluated_frame_indices":list(range(1,9)),
                 "lpips":.2,"ssim":.8,"psnr_db":20.}
            if mode==correct:row.update(lpips=.1,ssim=.9,psnr_db=22.)
            if mode.startswith(correct+"__"):
                arm=mode.split("__")[1]
                row.update(ablation=arm,lpips=.3,ssim=.7,psnr_db=18.,sampling_steps=8,cfg=1.,vae_dtype="float32",
                    start_noise_time=.5,generation_seconds=1.,prior_encode_seconds=.2,condition_seconds=.1,
                    standalone_inference_seconds_including_prior_encode=1.3,condition_sha256="changed")
                if arm=="zero_motion":row["pose_sha256"]="static"
                else:row["uve_sha256"]="ablated"
                if arm=="zero_uve":row["validity_sha256"]="disabled"
            rows.append(row)
    return samples,rows,correct


class StrongAblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_cpu_conditions_preserve_all_controls_and_never_access_future(self):
        own=observed();donor=observed("b","2018-01-02",60.);donor["uve_features"]*=2
        conditions,metadata,seconds=evaluate.build_ablation_conditions(own,donor,device="cpu")
        checks=evaluate.check_condition_controls(conditions)
        self.assertGreater(checks["wrong_uve_feature_max_abs_difference"],0)
        self.assertGreater(checks["zero_motion_pose_max_abs_difference"],0)
        self.assertTrue(all(m["speed_mps"]==20. for m in metadata.values()))
        self.assertTrue(all(v>=0 for v in seconds.values()))
        self.assertTrue(torch.equal(conditions["wrong_uve"][:,:,720:1104],
            donor["uve_features"][-1][None,None].expand(1,3,-1,-1,-1)))
        self.assertFalse(torch.cuda.is_initialized())

    def test_donor_history_cutoff_split_route_and_dev_boundary_are_enforced(self):
        own=observed()
        for change in ("same_route","test","future_feature","shape"):
            donor=observed("b","2018-01-02")
            if change=="same_route":donor["route"]=own["route"]
            elif change=="test":donor["partition"]="test"
            elif change=="future_feature":donor["history_timestamp_s"][-1]=1.4
            else:donor["uve_features"]=donor["uve_features"][:,:,:,:2]
            with self.subTest(change=change),self.assertRaises(ValueError):
                evaluate.build_ablation_conditions(own,donor,device="cpu")
        own["partition"]="test"
        with self.assertRaises(ValueError):evaluate.build_ablation_conditions(own,observed("b","2018-01-02"),device="cpu")

    def test_stationary_zero_motion_is_allowed_and_control_mutations_are_rejected(self):
        conditions,_,_=evaluate.build_ablation_conditions(observed(speed=0.),observed("b","2018-01-02"),device="cpu")
        self.assertEqual(evaluate.check_condition_controls(conditions)["zero_motion_pose_max_abs_difference"],0.)
        for mode,channel in (("zero_uve",0),("zero_uve",1104),("wrong_uve",0),("zero_motion",720)):
            changed={k:v.clone() for k,v in conditions.items()};changed[mode][0,0,channel,0,0]+=1
            with self.subTest(mode=mode,channel=channel),self.assertRaises(ValueError):evaluate.check_condition_controls(changed)

    def test_donor_mapping_is_predeclared_order_invariant_and_crossroute(self):
        samples=cohort();mapping=evaluate.deterministic_donors(samples,17)
        self.assertEqual(mapping,evaluate.deterministic_donors(list(reversed(samples)),17))
        by_id={s["sample_id"]:s for s in samples}
        for sid,donor in mapping.items():self.assertNotEqual(by_id[sid]["route"],by_id[donor]["route"])

    def test_missing_reference_is_explicit_pending_only_for_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            result=evaluate.read_reference(directory,{},[],evaluate.CANDIDATES[0],allow_pending=True)
            self.assertEqual(result["status"],"pending_reference");self.assertFalse(result["ready_for_gpu"])
            self.assertIn("results.json",result["missing"])
            with self.assertRaises(FileNotFoundError):evaluate.read_reference(directory,{},[],evaluate.CANDIDATES[0])
            with self.assertRaises(ValueError):evaluate.read_reference(directory,{},[],"gaussian",allow_pending=True)

    def test_actual_reference_arrays_are_bound_to_hashes_and_recipient_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);sid="dev"
            condition=torch.randn(1,3,1105,2,3);noise=torch.randn(1,48,3,2,3)
            seed=torch.randn(1,48,1,2,3);prior=torch.randn_like(noise);rgb=torch.zeros(8,8,3,dtype=torch.uint8)
            evaluate.atomic_npz(root/"inputs.npz",condition=condition.numpy(),gaussian_noise=noise.numpy(),
                initial_latent=seed.numpy(),observed_rgb=rgb.numpy())
            evaluate.atomic_npz(root/"prior.npz",static_prior=prior.numpy())
            record={"sample_id":sid,"file":"inputs.npz","sha256":evaluate.sha256(root/"inputs.npz")}
            prior_record={"sample_id":sid,"prior_file":"prior.npz","prior_file_sha256":evaluate.sha256(root/"prior.npz"),
                          "observed_rgb_sha256":evaluate.tensor_digest(rgb)}
            correct={"sample_id":sid,**evaluate.condition_hashes(condition),**evaluate.initialization_hashes(seed,noise,prior,.5)}
            values,p=evaluate.verify_reference_inputs(root,sid,record,prior_record,correct)
            self.assertTrue(torch.equal(p,prior));self.assertTrue(torch.equal(values["initial_latent"],seed))
            changed=dict(correct,noise_sha256="changed")
            with self.assertRaises(ValueError):evaluate.verify_reference_inputs(root,sid,record,prior_record,changed)
            with self.assertRaises(ValueError):evaluate.verify_reference_inputs(root,"other",record,prior_record,correct)
            prior_record["observed_rgb_sha256"]="changed"
            with self.assertRaises(ValueError):evaluate.verify_reference_inputs(root,sid,record,prior_record,correct)

    def test_summary_has_paired_route_ci_all_baselines_and_never_test_pass(self):
        samples,rows,correct=rows_fixture();result=evaluate.summarize(rows,samples,correct)
        self.assertEqual(len(result["summary"]),12);self.assertFalse(result["overall_passed"])
        self.assertFalse(result["test_evaluated"])
        self.assertTrue(result["development_quality_gate"][correct]["all_three_baselines_passed_on_dev"])
        for mode,metrics in result["ablation_minus_correct"].items():
            self.assertAlmostEqual(metrics["lpips"]["route_bootstrap_95pct"][0],.2)
            self.assertEqual(len(metrics["lpips"]["per_route"]),4)
            self.assertFalse(result["development_quality_gate"][mode]["all_three_baselines_passed_on_dev"])
        self.assertEqual(result["bootstrap_draws"],10000);self.assertEqual(result["bootstrap_seed"],17)

    def test_wrong_hashes_timing_labels_and_dev_coverage_are_rejected(self):
        samples,rows,correct=rows_fixture();index=next(i for i,r in enumerate(rows) if r.get("ablation")=="zero_uve")
        for key,value in (("noise_sha256","other"),("prior_sha256","other"),("pose_sha256","other"),
                          ("partition","test"),("ablation","zero_motion"),
                          ("standalone_inference_seconds_including_prior_encode",1.1)):
            bad=copy.deepcopy(rows);bad[index][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):evaluate.summarize(bad,samples,correct)
        with self.assertRaises(ValueError):evaluate.summarize(rows[:-1],samples,correct)
        with self.assertRaises(ValueError):evaluate.summarize(rows,samples[:-1],correct)
        with self.assertRaises(ValueError):evaluate.validate_ablation_hashes(rows[index],rows[index],"unknown")

    def test_reference_header_rejects_incomplete_or_changed_sampler_and_sources(self):
        samples=cohort();ids=sorted(s["sample_id"] for s in samples)
        plan={"schema":"miniworld-image-strong-development-v1","cohort":"newdev32","reused_rows":256,"new_rows":64,
              "sampling_steps":8,"cfg":1.,"vae_dtype":"float32","rho":.5,"scale":.01,"seed":17,
              "manifest_sha256":"manifest","cache_index_sha256":"cache","metric_frames":list(range(1,9)),
              "samples":samples,"code_sha256":{}}
        inv={"manifest_sha256":"manifest","cache_index_sha256":"cache"}
        rows=[dict(sample,mode=m) for sample in samples for m in evaluate.REFERENCE_MAIN_MODES]
        supplemental=[dict(sample,mode="image_auxiliary2048_rho0.5") for sample in samples]
        results={"plan":plan,"rows":rows,"historical_weak_rows":supplemental}
        progress={"stage":"complete","rows":320,"reused_rows":256,"new_rows":64}
        with patch.object(evaluate,"REFERENCE_SOURCES",()):
            evaluate.reference_header(plan,results,rows,progress,inv,ids)
            for key,value in (("sampling_steps",4),("rho",.25),("metric_frames",list(range(9))),
                              ("code_sha256",{"unexpected.py":"hash"})):
                changed=copy.deepcopy(plan);changed[key]=value
                with self.subTest(key=key),self.assertRaises(ValueError):
                    evaluate.reference_header(changed,{**results,"plan":changed},rows,progress,inv,ids)
            with self.assertRaises(ValueError):evaluate.reference_header(plan,results,rows,{"stage":"running"},inv,ids)


    def test_main320_rejects_supplemental_contamination_and_weak32_is_never_selected(self):
        samples=cohort();ids=sorted(s["sample_id"] for s in samples)
        rows=[dict(sample,mode=m) for sample in samples for m in evaluate.REFERENCE_MAIN_MODES]
        supplemental=[dict(sample,mode="image_auxiliary2048_rho0.5") for sample in samples]
        selected=evaluate.verify_row_boundary(rows,supplemental,ids)
        self.assertEqual(len(selected),288)
        self.assertFalse(any(r["mode"] in ("bridge2048_rho0.5","image_auxiliary2048_rho0.5") for r in selected))
        for changed in (rows+supplemental,rows[:-1]+[supplemental[0]],rows[:-1]+[rows[0]]):
            with self.assertRaises(ValueError):evaluate.verify_row_boundary(changed,supplemental,ids)
        for changed in (supplemental[:-1],supplemental[:-1]+[supplemental[0]],rows[:32]):
            with self.assertRaises(ValueError):evaluate.verify_row_boundary(rows,changed,ids)
        from audit_miniworld_image_strong_ablations import reference_origins
        from audit_miniworld_lora_common import Checks
        plan={"candidate_mode":evaluate.CANDIDATES[0],"reference_main_rows":320,
              "reference_supplemental_weak_rows":32,"historical_weak_rows_copied":0}
        ref={"rows":rows,"historical_weak_rows":supplemental,"plan":{"historical_weak_reference":{"audit":"bound"}}}
        audit={"historical_weak_rows":32,"historical_weak_comparison_verified":{
            "reference_binding":{"audit":"bound"},"outside_frozen_baseline_matrix":True}}
        origins=reference_origins(plan,ref,audit,ids,Checks())
        self.assertEqual(set(origins),{(r["sample_id"],r["mode"]) for r in selected})
        with self.assertRaises(AssertionError):
            reference_origins(dict(plan,historical_weak_rows_copied=32),ref,audit,ids,Checks())

    def test_completed_reference_without_audit_cannot_generate(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name in ("plan.json","results.json","rows.jsonl","progress.json","input-files.json","prior-encodings.json"):
                (root/name).write_text("{}")
            pending=evaluate.read_reference(root,{},[],evaluate.CANDIDATES[0],allow_pending=True)
            self.assertEqual(pending["missing"],["audit.json"]);self.assertFalse(pending["ready_for_gpu"])
            with self.assertRaises(FileNotFoundError):evaluate.read_reference(root,{},[],evaluate.CANDIDATES[0])

    def test_strong_checkpoint_choice_and_reference_directory_are_fixed(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);inv={"manifest_path":str(root/"data/manifest.json")}
            for mode in ("bridge2048_rho0.5","image_auxiliary2048_rho0.5"):
                with self.assertRaises(ValueError):evaluate.read_reference(root,inv,[],mode,allow_pending=True)
            with self.assertRaises(ValueError):
                evaluate.read_reference(root/"image-auxiliary-evaluation-2048",inv,[],evaluate.CANDIDATES[0],allow_pending=True)
            pending=evaluate.read_reference(root/"image-strong-evaluation-2048",inv,[],evaluate.CANDIDATES[0],allow_pending=True)
            self.assertFalse(pending["ready_for_gpu"])


    def test_independent_reference_audit_bindings_cannot_be_substituted(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source={}
            for key,name in (("plan","plan.json"),("results","results.json"),("rows","rows.jsonl"),
                             ("inputs","input-files.json"),("prior_encodings","prior-encodings.json")):
                (root/name).write_text("{}")
                source[key]=evaluate.sha256(root/name)
            source.update(manifest="manifest",cache_index="cache",
                audit_code=evaluate.sha256(ROOT/"scripts/audit_miniworld_image_strong_evaluation.py"),
                audit_common=evaluate.sha256(ROOT/"scripts/audit_miniworld_lora_common.py"))
            plan={"historical_weak_reference":{"audit":"weak-sha"}}
            result={"historical_weak_comparison":{"not_part_of_frozen_baseline_matrix":True,"historical_timing_not_compared":True}}
            binding={"image_strong":{"checkpoint_sha256":"strong-sha"}}
            value={"schema":"miniworld-image-strong-development-audit-v1","status":"passed","rows":320,
                "windows":32,"historical_weak_rows":32,"source_sha256":source,"training_audit_bindings":binding,
                "historical_weak_comparison_verified":{"reference_binding":plan["historical_weak_reference"],
                    "copied_weak_rows_exact":32,"outside_frozen_baseline_matrix":True}}
            inv={"manifest_sha256":"manifest","cache_index_sha256":"cache"}
            def write(v):(root/"audit.json").write_text(json.dumps(v))
            write(value)
            with patch.object(evaluate,"bind_training_audits",return_value=binding):
                self.assertEqual(evaluate.verify_reference_audit(root,plan,result,inv),value)
                for mutation in ("status","source","training","supplemental"):
                    bad=copy.deepcopy(value)
                    if mutation=="status":bad["status"]="pending"
                    elif mutation=="source":bad["source_sha256"]["results"]="changed"
                    elif mutation=="training":bad["training_audit_bindings"]={}
                    else:bad["historical_weak_comparison_verified"]["outside_frozen_baseline_matrix"]=False
                    write(bad)
                    with self.subTest(mutation=mutation),self.assertRaises(ValueError):
                        evaluate.verify_reference_audit(root,plan,result,inv)
                write(value);(root/"input-files.json").write_text("changed")
                with self.assertRaises(ValueError):evaluate.verify_reference_audit(root,plan,result,inv)


if __name__=="__main__":unittest.main(verbosity=2)
