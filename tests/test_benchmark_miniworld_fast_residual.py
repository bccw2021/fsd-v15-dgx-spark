"""CPU contracts for residual reference gating and precision benchmark schedule."""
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
sys.path[:0]=[str(ROOT/"scripts"),str(ROOT/"source/MiniWorld")]
import torch
from torch import nn
import benchmark_miniworld_fast_residual as bench
from evaluate_miniworld_lora_ablations import OBSERVED_FIELDS


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_missing_independent_reference_only_pending_and_no_model_initialization(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);manifest=root/"data/manifest.json";manifest.parent.mkdir();manifest.write_text("{}")
            inv={"manifest_path":str(manifest)};directory=root/"deterministic-residual-evaluation-2048"
            result=bench.read_reference(directory,inv,[],allow_pending=True)
            self.assertEqual(result["status"],"pending_reference");self.assertFalse(result["ready_for_gpu"])
            self.assertIn("audit.json",result["missing"])
            with self.assertRaises(FileNotFoundError):bench.read_reference(directory,inv,[])
            with self.assertRaises(ValueError):bench.read_reference(root/"other",inv,[],allow_pending=True)
            argv=["benchmark","--reference",str(directory),"--data-run",str(root),"--out",str(root/"out"),"--metadata-only"]
            def pending(*args,**kwargs):
                self.assertFalse(torch.is_grad_enabled());self.assertFalse(torch.is_inference_mode_enabled())
                return result
            with patch.object(sys,"argv",argv),patch.object(bench,"inventory",return_value=inv),\
                    patch.object(bench,"newdev_ids",return_value=[]),patch.object(bench,"read_reference",side_effect=pending),\
                    patch.object(bench,"setup",side_effect=AssertionError("GPU setup")),\
                    patch.object(bench,"load_sample",side_effect=AssertionError("Pending loaded payload")):
                capture=io.StringIO()
                with redirect_stdout(capture):bench.main()
                output=json.loads(capture.getvalue());self.assertFalse(output["ready_for_gpu"]);self.assertFalse(output["cuda_initialized"])
                self.assertFalse((root/"out").exists())

    def test_all_four_exact_parities_and_three_identical_repetitions(self):
        selected=["a","b","c","d"];called=[]
        rows=bench.run_parities(selected,lambda sid:called.append(sid) or {"rgb_exact":True,"latent_exact":True})
        self.assertEqual(called,selected);self.assertEqual(len(rows),4)
        for failure in range(4):
            called=[]
            def verify(sid):
                called.append(sid);return {"rgb_exact":True,"latent_exact":len(called)!=failure+1}
            with self.assertRaises(ValueError):bench.run_parities(selected,verify)
            self.assertEqual(len(called),failure+1)
        rgb=np.zeros((2,2,2,3),np.uint8);latent=np.zeros((1,2,3,2,2),np.float32)
        runs=[(rgb.copy(),latent.copy(),{}) for _ in range(3)];bench.assert_repeat_exact(runs)
        for change in ("rgb","latent","count"):
            altered=copy.deepcopy(runs)
            if change=="rgb":altered[1][0][0,0,0,0]=1
            elif change=="latent":altered[2][1][0,0,1,0,0]=1
            else:altered.pop()
            with self.subTest(change=change),self.assertRaises(ValueError):bench.assert_repeat_exact(altered)

    def test_steady_graph_guard_and_parameter_module_identity(self):
        for arm,before,warm,steady in (("original_fp32",0,0,0),("fused_bf16",0,29,29),("merged_fused_bf16",29,29,29)):
            bench.assert_steady_graphs(arm,before,warm,steady)
        for values in (("fused_bf16",0,0,0),("fused_bf16",0,29,30),("original_fp32",0,0,1),("unknown",0,1,1)):
            with self.subTest(values=values),self.assertRaises((ValueError,RuntimeError)):bench.assert_steady_graphs(*values)
        net=nn.Sequential(nn.Linear(3,3),nn.SiLU());before=bench.module_identity(net);params=bench.parameter_versions(net)
        previous=net[0];net[0]=nn.Linear(3,3)
        self.assertNotEqual(bench.module_identity(net),before);self.assertNotEqual(bench.parameter_versions(net),params)
        net[0]=previous;self.assertEqual(bench.module_identity(net),before);self.assertEqual(bench.parameter_versions(net),params)
        net[1].forward=lambda value:value
        self.assertNotEqual(bench.module_identity(net),before)
        del net[1].forward;self.assertEqual(bench.module_identity(net),before)
        with torch.no_grad():net[0].weight.add_(1.)
        self.assertNotEqual(bench.parameter_versions(net),params)

    def test_actual_input_reader_preserves_no_gaussian_seed_and_prior(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);sid="dev-window";seed=torch.zeros(1,48,1,16,28);condition=torch.zeros(1,3,1105,16,28)
            condition[:,:,1104:]=1;prior=torch.zeros(1,48,3,16,28);rgb=torch.zeros(9,256,448,3,dtype=torch.uint8)
            sample={key:None for key in OBSERVED_FIELDS};sample.update(sample_id=sid,partition="dev",split="val",initial_latent=seed,rgb=rgb,
                target_latents=object(),future_pose=object(),gaussian_noise=object())
            ip=root/"input.npz";pp=root/"prior.npz"
            bench.atomic_npz(ip,condition=condition.numpy(),initial_latent=seed.numpy(),observed_rgb=rgb[0].numpy());bench.atomic_npz(pp,static_prior=prior.numpy())
            ref={"directory":root,"inputs":{sid:{"file":ip.name,"sha256":bench.sha256(ip)}},
                "priors":{sid:{"file":pp.name,"sha256":bench.sha256(pp)}},"lookup":{sid:bench.input_hashes(seed,condition,prior)}}
            source,c,p=bench.load_reference_inputs(ref,sample)
            self.assertEqual(set(source),set(OBSERVED_FIELDS));self.assertTrue(torch.equal(c,condition));self.assertTrue(torch.equal(p,prior))
            sample["initial_latent"]=seed+1
            with self.assertRaises(ValueError):bench.load_reference_inputs(ref,sample)
            sample["initial_latent"]=seed
            bench.atomic_npz(ip,condition=condition.numpy(),initial_latent=seed.numpy(),observed_rgb=rgb[0].numpy(),gaussian_noise=prior.numpy())
            ref["inputs"][sid]["sha256"]=bench.sha256(ip)
            with self.assertRaises(ValueError):bench.load_reference_inputs(ref,sample)

    def test_reference_audit_binds_six_files_data_sources_and_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);directory=root/"residual";directory.mkdir();strong=root/"strong";strong.mkdir()
            required=("plan.json","results.json","rows.jsonl","progress.json","input-files.json","prior-encodings.json","audit.json")
            for name in required:(directory/name).write_text("{}");(strong/name).write_text("{}")
            for name in ("audit_miniworld_deterministic_residual_evaluation.py","audit_miniworld_lora_common.py"):
                path=root/"scripts"/name;path.parent.mkdir(exist_ok=True);path.write_text(name)
            fields={"plan":"plan.json","results":"results.json","rows":"rows.jsonl","inputs":"input-files.json",
                    "prior_encodings":"prior-encodings.json","progress":"progress.json"}
            proof={"schema":"miniworld-deterministic-residual-development-audit-v1","status":"passed","windows":32,"rows":352,
                "new_metric_rows_recomputed":32,"copied_rows_exact":320,"historical_weak_rows_copied":0,
                "overall_passed":False,"gpu_used":False,"test_images_or_predictions_read":False,
                "gaussian_and_future_fields_absent_from_actual_inputs":True,"recipient_seed_prior_condition_unchanged":True,
                "summary_recomputed":{},"comparisons_recomputed":{},"development_quality_gate_recomputed":{},"training_audit_binding":{"bound":True},
                "source_sha256":{**{key:bench.sha256(directory/name) for key,name in fields.items()},"manifest":"manifest","cache_index":"cache",
                    "audit_code":bench.sha256(root/"scripts/audit_miniworld_deterministic_residual_evaluation.py"),
                    "audit_common":bench.sha256(root/"scripts/audit_miniworld_lora_common.py")}}
            (directory/"audit.json").write_text(json.dumps(proof))
            plan={"reference":{"directory":str(strong),**{name.replace(".","_")+"_sha256":bench.sha256(strong/name) for name in required}}}
            results={"summary":{},"candidate_minus_comparisons":{},"development_quality_gate":{}}
            inv={"manifest_path":str(root/"data/manifest.json"),"manifest_sha256":"manifest","cache_index_sha256":"cache"}
            with patch.object(bench,"ROOT",root),patch.object(bench,"bind_residual_training",return_value={"bound":True}):
                bench.verify_reference_audit(directory,plan,results,inv)
                for key,name in fields.items():
                    path=directory/name;before=path.read_text();path.write_text(before+" ")
                    with self.subTest(changed=key),self.assertRaises(ValueError):bench.verify_reference_audit(directory,plan,results,inv)
                    path.write_text(before)
                with patch.object(bench,"bind_residual_training",return_value={"bound":False}):
                    with self.assertRaises(ValueError):bench.verify_reference_audit(directory,plan,results,inv)
                bad=copy.deepcopy(proof);bad["status"]="pending";(directory/"audit.json").write_text(json.dumps(bad))
                with self.assertRaises(ValueError):bench.verify_reference_audit(directory,plan,results,inv)


if __name__=="__main__":unittest.main()
