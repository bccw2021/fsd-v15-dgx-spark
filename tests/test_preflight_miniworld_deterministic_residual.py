"""CPU contracts for the disposable residual preflight, with real checkpoints."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"source/MiniWorld")]
import torch
from torch import nn
import miniworld_deterministic_residual as residual
import preflight_miniworld_deterministic_residual as preflight
from test_miniworld_image_auxiliary_training import fixture, vae_fixture, TinyMetric
from test_miniworld_deterministic_residual import Probe


class PreflightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_capture_restores_all_globals_after_success_and_exception(self):
        sample, condition, prior = fixture()
        original = (residual.forward_causal_prefix, residual.predict_active_residual, residual.decode_active_future)
        with patch.object(residual, "forward_causal_prefix", side_effect=lambda net,x,t,c:net(x,t,c)) as forward:
            for step in preflight.STEPS:
                net = Probe(context=True)
                with preflight.capture_residual_trace() as trace:
                    loss, metrics = residual.deterministic_residual_loss(net, sample, condition, step=step,
                        static_prior=prior, vae=vae_fixture(), perceptual=TinyMetric(), device="cpu",
                        rgb_weight=.5, perceptual_weight=1.)
                self.assertIs(residual.forward_causal_prefix, forward)
                self.assertIs(residual.predict_active_residual, original[1])
                self.assertIs(residual.decode_active_future, original[2])
                loss.backward()
                result = preflight.check_trace(trace, sample, condition, prior, step, metrics, loss.detach())
                self.assertEqual(len(net.calls), step%2+1)
                self.assertEqual(result["generated_identity_max_abs_error"], 0.)
                self.assertFalse(result["flow_parity_applicable"])
                self.assertEqual(result["extra_diagnostic_model_forwards"], 0)
                self.assertGreater(float(net.values.grad.abs().sum()), 0)
            with self.assertRaisesRegex(RuntimeError, "injected failure"):
                with preflight.capture_residual_trace(): raise RuntimeError("injected failure")
            self.assertIs(residual.forward_causal_prefix, forward)
        self.assertEqual((residual.forward_causal_prefix, residual.predict_active_residual,
                          residual.decode_active_future), original)

    def test_trace_rejects_teacher_prefix_wrong_times_and_inference_tensors(self):
        sample, condition, prior = fixture()
        with patch.object(residual, "forward_causal_prefix", side_effect=lambda net,x,t,c:net(x,t,c)):
            with preflight.capture_residual_trace() as trace:
                loss, metrics = residual.deterministic_residual_loss(Probe(True), sample, condition,
                    step=1025, static_prior=prior, vae=vae_fixture(), perceptual=TinyMetric(),
                    device="cpu", rgb_weight=.5, perceptual_weight=1.)
        for change in ("teacher", "time", "inference", "weight"):
            changed = {**trace, "decoder": dict(trace["decoder"]), "forwards": [dict(r) for r in trace["forwards"]]}
            metadata = dict(metrics)
            if change == "teacher": changed["decoder"]["prefix"] = sample["target_latents"][:,:,1:2]
            elif change == "time": changed["forwards"][1]["time"] = torch.ones(1,3)
            elif change == "inference": changed["prefix_is_inference"] = True
            else: metadata["rgb_weight"] = .05
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                preflight.check_trace(changed, sample, condition, prior, 1025, metadata, loss.detach())

    def test_exact_frozen_digest_includes_buffers_scale_and_bfloat16(self):
        module = nn.Linear(2,2); module.weight.requires_grad_(False)
        module.register_buffer("example", torch.ones(2, dtype=torch.bfloat16))
        scale = [torch.zeros(2), torch.ones(2)]; modules = (("base",module),)
        before = preflight.frozen_state(modules, scale)
        self.assertIn("base.parameter.weight", before["tensors"])
        self.assertNotIn("base.parameter.bias", before["tensors"])
        self.assertIn("base.buffer.example", before["tensors"])
        with torch.no_grad(): module.bias.add_(1)
        self.assertEqual(before, preflight.frozen_state(modules,scale))
        for tensor in (module.weight, module.example, scale[0]):
            with torch.no_grad(): tensor.add_(1)
            self.assertNotEqual(before, preflight.frozen_state(modules,scale))
            with torch.no_grad(): tensor.sub_(1)
            # FP32 add/sub is not generally exact; reset the baseline here.
            before = preflight.frozen_state(modules,scale)
        self.assertEqual(preflight.state_digest(torch.tensor(3.)), preflight.state_digest(torch.tensor(3.)))
        self.assertNotEqual(preflight.state_digest(torch.tensor(3.)), preflight.state_digest(torch.tensor([3.])))

    def test_metadata_mode_reads_no_payload_and_refuses_nontrain(self):
        inv = {"data_rows": {"one": {"eval_partition":"train"}, "two": {"eval_partition":"train"}}}
        args = SimpleNamespace(data_run=ROOT, parent=ROOT/"not-read.pt", prior_cache=ROOT,
                               out=ROOT/"not-created", metadata_only=True)
        get = lambda sid: self.fail("Metadata mode read a training payload")
        output = io.StringIO()
        with patch.object(preflight, "parser") as parser, patch.object(preflight, "load_metric", return_value=(None,{})), \
             patch.object(preflight, "data_access", return_value=(inv,get)), \
             patch.object(preflight, "config_for", return_value=({"warm_start":{"sha256":"parent"}},["one","two"],{},{})), \
             patch.object(preflight, "sample_order", side_effect=["one","two"]), \
             patch.object(preflight, "load_model", side_effect=AssertionError("Metadata loaded GPU model")), redirect_stdout(output):
            parser.return_value.parse_args.return_value = args
            preflight.main()
        result = json.loads(output.getvalue())
        self.assertEqual(result["status"], "passed"); self.assertFalse(result["cuda_initialized"])
        self.assertEqual(result["loss_kind"], residual.LOSS_KIND)
        self.assertEqual([x["global_step"] for x in result["chosen"]], [1024,1025])
        self.assertFalse(any(x["gaussian_noise_used"] for x in result["chosen"]))
        inv["data_rows"]["two"]["eval_partition"] = "dev"
        with patch.object(preflight,"sample_order",side_effect=["one","two"]),self.assertRaises(ValueError):
            preflight.chosen_tasks(["one","two"],inv)

    def test_real_checkpointed_model_two_adam_updates_only_change_adapters(self):
        from miniworld.miniworld import MiniWorldModel
        from miniworld.vae.wan22_vae import WanVAE_
        from miniworld_conditioned import inject_uve_conditioner, pack_spatial_condition
        from miniworld_lora import inject_attention_lora
        torch.manual_seed(125)
        net = MiniWorldModel(in_channels=4,hidden_size=32,cond_dim=8,depth=2,num_heads=4,
            patch_size=1,input_size=(2,2),num_frames=3,cond_per_token=True,cond_dropout_prob=0.,
            adaln_lora_dim=8,use_checkpoint=True)
        with torch.no_grad():
            for name,p in net.named_parameters():
                if "norm" in name and name.endswith("weight"): p.fill_(1)
                else: p.normal_(std=.08)
        uve = inject_uve_conditioner(net,feature_channels=7,bottleneck=8)
        lora = inject_attention_lora(net,rank=8,alpha=8)
        decoder = WanVAE_(dim=4,dec_dim=4,z_dim=4,dim_mult=[1,2,4,4],temperal_downsample=[False,True,True])
        decoder.eval().requires_grad_(False)
        vae = SimpleNamespace(model=decoder,scale=[torch.zeros(4),torch.ones(4)]); metric = TinyMetric()
        sample, pose, prior = fixture()
        condition = pack_spatial_condition(pose,torch.randn(1,3,7,2,2),torch.ones(1,3,1,2,2))
        parameters = preflight.verify_trainable_set(net,uve,lora)
        optimizer = preflight.optimizer_for(uve,lora)
        # Synthetic Adam state exercises step bookkeeping; this is not an
        # assertion about the real parent's optimizer, which GPU mode verifies.
        for parameter in parameters:
            optimizer.state[parameter] = {"step":torch.tensor(1024.),
                "exp_avg":torch.zeros_like(parameter),"exp_avg_sq":torch.zeros_like(parameter)}
        modules = (("base",net),("vae",decoder),("lpips",metric))
        before = preflight.frozen_state(modules,vae.scale); versions = preflight.frozen_signature(modules)
        for step in preflight.STEPS:
            optimizer.zero_grad(set_to_none=True)
            initial = [preflight.state_digest(group.state_dict()) for group in (uve,lora)]
            with preflight.capture_residual_trace() as trace:
                loss,metrics = residual.deterministic_residual_loss(net,sample,condition,step=step,
                    static_prior=prior,vae=vae,perceptual=metric,device="cpu",rgb_weight=.5,perceptual_weight=1.)
            loss.backward()
            for name,group in (("uve",uve),("lora",lora)):
                self.assertGreater(preflight.gradient_summary(group.parameters(),name)["gradient_l1"],0)
            preflight.check_trace(trace,sample,condition,prior,step,metrics,loss.detach())
            torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True); optimizer.step()
            preflight.check_frozen(modules,versions)
            self.assertEqual(before,preflight.frozen_state(modules,vae.scale))
            self.assertTrue(all(int(v["step"])==step+1 for v in optimizer.state.values()))
            self.assertTrue(all(old!=preflight.state_digest(group.state_dict()) for old,group in zip(initial,(uve,lora))))
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__": unittest.main(verbosity=2)
