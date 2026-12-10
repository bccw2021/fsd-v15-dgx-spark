"""CPU step-count controls, four-parity gate, and route quality contracts."""
from __future__ import annotations
import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"scripts"),str(ROOT/"source/MiniWorld"),str(ROOT/"tests")]
import torch
import evaluate_miniworld_image_strong_steps as study
from evaluate_miniworld_prior_bridge import PAIRED_HASHES
from miniworld_causal_warm_start import sample_causal_warm_start
from test_miniworld_sequential_fast import model,tensors,RecordingNet
from test_miniworld_causal_warm_start import independent_actual_time_reference


def samples():
    return [{"sample_id":f"route{r}-sample{i}","route":f"route{r}","recording_day":f"day{r}",
             "partition":"dev","split":"val"} for r in range(4) for i in range(8)]


class StepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_steps8_calls_and_latents_exactly_match_original_warm_sampler(self):
        seed,noise,condition=tensors(3);prior=torch.randn(noise.shape,generator=torch.Generator().manual_seed(71))
        net=RecordingNet(model());rng=torch.get_rng_state().clone();chunks=[]
        expected=sample_causal_warm_start(net,seed,condition,gaussian_noise=noise,static_prior=prior,
            start_noise_time=.5,steps=8,cfg_scale=1.,chunk_size=2,timestep_shift=2.667)
        original=net.calls;net.calls=[]
        result=study.sample_steps(net,seed,condition,noise,prior,steps=8,timestep_shift=2.667,
            on_chunk=lambda value,record:chunks.append((value.clone(),record)))
        self.assertTrue(torch.equal(expected.latents,result.latents));self.assertEqual(len(original),17)
        self.assertEqual(len(net.calls),17);self.assertEqual([r[1]["new_rgb_frames"] for r in chunks],[4,4])
        for a,b in zip(original,net.calls):
            for field in ("x","t","y","drop"):self.assertTrue(torch.equal(a[field],b[field]))
            self.assertEqual((a["offset"],a["return_kv"]),(b["offset"],b["return_kv"]))
            if a["past"] is None:self.assertIsNone(b["past"])
            else:
                for akv,bkv in zip(a["past"],b["past"]):
                    for aa,bb in zip(akv,bkv):self.assertTrue(torch.equal(aa,bb))
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))

    def test_low_steps_match_independent_actual_time_integrator_and_preserve_inputs(self):
        for steps in study.STEPS:
            with self.subTest(steps=steps):
                seed,noise,condition=tensors(3);prior=torch.randn(noise.shape,generator=torch.Generator().manual_seed(72))
                prior[:,:,:1]=999;before=[x.clone() for x in (seed,noise,condition,prior)]
                net=RecordingNet(model());rng=torch.get_rng_state().clone()
                expected=independent_actual_time_reference(net.net,seed,condition,noise,prior,t0=.5,steps=steps,cfg=1.)
                result=study.sample_steps(net,seed,condition,noise,prior,steps=steps,timestep_shift=2.667)
                torch.testing.assert_close(result.latents,expected,rtol=2e-5,atol=2e-6)
                self.assertEqual(result.metadata["model_forward_calls"],2*steps+1)
                self.assertEqual(result.metadata["steps_per_chunk"],steps)
                self.assertEqual(max(float(c["t"].max()) for c in net.calls),.5)
                self.assertTrue(torch.equal(result.latents[:,:,:1],seed));self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                for a,b in zip((seed,noise,condition,prior),before):self.assertTrue(torch.equal(a,b))
        seed,noise,condition=tensors(3)
        for steps in (0,3,5,True,1.0):
            with self.subTest(invalid=steps),self.assertRaises(ValueError):
                study.sample_steps(model(),seed,condition,noise,noise,steps=steps,timestep_shift=2.667)

    def test_all_four_exact_parities_precede_every_low_step_and_any_failure_stops(self):
        cohort=samples();previews=study.fixed_previews(cohort);events=[]
        def verify(sample):events.append(("parity",sample["sample_id"]));return {"rgb_exact":True,"latent_exact":True}
        def predict(sample,steps):events.append(("generate",sample["sample_id"],steps));return ("rgb","latent",{})
        outputs=[]
        study.run_after_four_parities(cohort,previews,verify=verify,predict=predict,record=lambda *args:outputs.append(args))
        self.assertEqual([event[0] for event in events[:4]],["parity"]*4)
        self.assertEqual(len(events),100);self.assertEqual(len(outputs),96)
        self.assertEqual([row[1] for row in outputs[:3]],[1,2,4])
        for failure in range(4):
            calls=[]
            def fail(sample):
                calls.append(sample["sample_id"])
                return {"rgb_exact":True,"latent_exact":len(calls)!=failure+1}
            with self.subTest(failure=failure),self.assertRaises(ValueError):
                study.run_after_four_parities(cohort,previews,verify=fail,
                    predict=lambda *a:self.fail("Low-step generation before all four parity passes"),record=lambda *a:None)
        changed=copy.deepcopy(cohort);changed[0]["partition"]="test"
        with self.assertRaises(ValueError):study.run_after_four_parities(changed,previews,verify=verify,predict=predict,record=lambda *a:None)
        with self.assertRaises(ValueError):study.run_after_four_parities(cohort,list(reversed(previews)),verify=verify,predict=predict,record=lambda *a:None)

    def matrix(self):
        cohort=samples();rows=[]
        metrics={"repeat_current":(.10,.81),"incumbent":(.11,.82),"frozen_base":(.15,.75),
            study.CORRECT:(.12,.80),study.CORRECT+"__steps1":(.09,.80),
            study.CORRECT+"__steps2":(.09,.83),study.CORRECT+"__steps4":(.11,.82)}
        for sample in cohort:
            for mode in (*study.WARM_MODES,study.CORRECT,*(study.CORRECT+f"__steps{s}" for s in study.STEPS)):
                lpips,ssim=metrics.get(mode,(.14,.78))
                row={**sample,"mode":mode,"lpips":lpips,"ssim":ssim,"psnr_db":22.,"evaluated_frame_indices":list(range(1,9)),
                    **{key:sample["sample_id"]+key for key in PAIRED_HASHES},"noise_seed":17}
                if "__steps" in mode:
                    row.update(sampling_steps=int(mode.rsplit("steps",1)[1]),cfg=1.,start_noise_time=.5,vae_dtype="float32",
                        generation_seconds=1.,condition_seconds=.1,prior_encode_seconds=.2,standalone_inference_seconds_including_prior_encode=1.3,
                        decode_seconds=.6,sampler_and_overhead_seconds=.4,first_four_future_ready_seconds=.5,second_four_future_interval_seconds=.5)
                rows.append(row)
        return cohort,rows

    def test_future_only_route_ci_three_baselines_and_no_final_success(self):
        cohort,rows=self.matrix();summary=study.summarize(rows,cohort)
        first=summary["development_quality_gate"][study.CORRECT+"__steps1"]
        self.assertFalse(first["baseline_passed"]["repeat_current"])
        self.assertTrue(summary["development_quality_gate"][study.CORRECT+"__steps2"]["all_three_baselines_passed_on_dev"])
        ci=summary["low_steps_minus_eight_steps"][study.CORRECT+"__steps2"]["lpips"]
        self.assertEqual((ci["routes"],ci["bootstrap_replicates"],ci["bootstrap_seed"]),(4,10000,17))
        self.assertAlmostEqual(ci["route_equal_mean"],-.03)
        self.assertFalse(summary["overall_passed"]);self.assertFalse(summary["test_evaluated"])
        for change in ("seed","condition","framezero","dtype","cost","duplicate","missing"):
            altered=copy.deepcopy(rows);row=next(r for r in altered if "__steps" in r["mode"])
            if change=="seed":row["noise_seed"]=18
            elif change=="condition":row["condition_sha256"]="wrong"
            elif change=="framezero":row["evaluated_frame_indices"]=list(range(9))
            elif change=="dtype":row["vae_dtype"]="bfloat16"
            elif change=="cost":row["standalone_inference_seconds_including_prior_encode"]=1.
            elif change=="duplicate":altered.append(altered[0])
            else:altered.pop()
            with self.subTest(change=change),self.assertRaises(ValueError):study.summarize(altered,cohort)

    def test_metadata_pending_uses_independent_audit_reader_without_model_or_payload(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);manifest=root/"manifest.json";manifest.write_text("{}")
            args=SimpleNamespace(reference=root/"pending",data_run=root,out=root/"never-created",metadata_only=True)
            output=io.StringIO();inv={"manifest_path":str(manifest)}
            with patch.object(study,"parser") as parser,patch.object(study,"inventory",return_value=inv) as inventory, \
                 patch.object(study,"newdev_ids",return_value=[s["sample_id"] for s in samples()]), \
                 patch.object(study,"read_reference",return_value={"status":"pending_reference","ready_for_gpu":False,"missing":["audit.json"]}) as reader, \
                 patch.object(study,"load_sample",side_effect=AssertionError("Metadata opened payload")), \
                 patch.object(study,"MotionEngine",side_effect=AssertionError("Metadata opened model")),redirect_stdout(output):
                parser.return_value.parse_args.return_value=args;study.main()
            self.assertEqual(inventory.call_args.kwargs,{"partitions":{"dev"}})
            self.assertEqual(reader.call_args.args[3],study.CORRECT);self.assertTrue(reader.call_args.kwargs["allow_pending"])
            result=json.loads(output.getvalue());self.assertEqual(result["status"],"pending_reference")
            self.assertFalse(result["ready_for_gpu"]);self.assertFalse(result["cuda_initialized"])
            self.assertFalse(args.out.exists());self.assertFalse(torch.cuda.is_initialized())


if __name__=="__main__":unittest.main(verbosity=2)
