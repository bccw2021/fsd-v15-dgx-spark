"""CPU tests for restoration and split backward with reentrant checkpointing."""
from __future__ import annotations
from contextlib import redirect_stderr
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"scripts"),str(ROOT/"source/MiniWorld")]
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
import diagnose_miniworld_image_gradients as diagnose
import miniworld_image_auxiliary_training as helper


class Toy(nn.Module):
    def __init__(self):
        super().__init__();self.uve=nn.Parameter(torch.tensor([.2,.3]));self.lora=nn.Parameter(torch.tensor([-.1,.4]))
        self.frozen=nn.Parameter(torch.tensor([.5,.1]),requires_grad=False)
        self.recomputed=0

    def block(self,x):
        self.recomputed+=1
        return x*self.uve+x.square()*self.lora+self.frozen

    def forward(self):
        x=torch.tensor([.7,-.6],requires_grad=True)
        return checkpoint(self.block,x,use_reentrant=True)


class GradientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_capture_preserves_tensor_identity_and_restores_on_success_or_exception(self):
        original=helper.image_losses
        for failure in (False,True):
            rgb=torch.tensor(.2,requires_grad=True);perceptual=torch.tensor(.3,requires_grad=True)
            with patch.object(helper,"image_losses",return_value=(rgb,perceptual)) as mocked:
                try:
                    with diagnose.capture_image_losses() as values:
                        a,b=helper.image_losses(None,None,None)
                        self.assertIs(a,rgb);self.assertIs(b,perceptual)
                        self.assertIs(values["rgb"],rgb);self.assertIs(values["perceptual"],perceptual)
                        if failure:raise RuntimeError("intentional")
                except RuntimeError:
                    self.assertTrue(failure)
                self.assertIs(helper.image_losses,mocked)
            self.assertIs(helper.image_losses,original)
        with patch.object(helper,"image_losses",side_effect=ValueError("underlying failure")) as mocked:
            with self.assertRaises(ValueError):
                with diagnose.capture_image_losses():helper.image_losses(None,None,None)
            self.assertIs(helper.image_losses,mocked)

    def test_five_backwards_with_reentrant_checkpoint_match_independent_oracles_without_updates(self):
        model=Toy();groups={"uve":[("p",model.uve)],"lora":[("p",model.lora)]}
        before=diagnose.weights_digest(groups);versions=diagnose.parameter_versions((("model",model),))
        value=model();flow=(value-.6).square().mean();rgb=(value+.3).abs().mean();perceptual=value.square().sum()
        total=flow+.05*rgb+.1*perceptual
        components=diagnose.loss_components(total,{"rgb":rgb,"perceptual":perceptual})
        vectors,times=diagnose.backward_vectors(components,groups)
        self.assertEqual(tuple(vectors),diagnose.COMPONENTS);self.assertEqual(tuple(times),diagnose.COMPONENTS)
        self.assertGreaterEqual(model.recomputed,6)
        for component in diagnose.COMPONENTS:
            fresh=model();losses={"flow":(fresh-.6).square().mean(),"weighted_rgb":.05*(fresh+.3).abs().mean(),
                "weighted_lpips":.1*fresh.square().sum()}
            losses["combined_image"]=losses["weighted_rgb"]+losses["weighted_lpips"]
            losses["total"]=losses["flow"]+losses["combined_image"]
            model.zero_grad(set_to_none=True);losses[component].backward()
            torch.testing.assert_close(vectors[component]["uve"],model.uve.grad,rtol=1e-5,atol=1e-7)
            torch.testing.assert_close(vectors[component]["lora"],model.lora.grad,rtol=1e-5,atol=1e-7)
        self.assertEqual(diagnose.weights_digest(groups),before)
        self.assertEqual(diagnose.parameter_versions((("model",model),)),versions)
        self.assertIsNone(model.frozen.grad)
        self.assertTrue(all(v.dtype==torch.float32 and v.device.type=="cpu" for g in vectors.values() for v in g.values()))
        stats=diagnose.gradient_statistics(vectors)
        self.assertGreater(stats["all"]["image_to_flow_ratio"],0)
        self.assertLess(stats["all"]["linearity_residuals"]["total_minus_flow_and_image"]["relative_l2"],1e-6)

    def test_report_rounding_residuals_without_requiring_exact_sum_and_handle_zero_norms(self):
        vectors={c:{"uve":torch.tensor([1.,2.]),"lora":torch.tensor([3.])} for c in diagnose.COMPONENTS}
        values=diagnose.gradient_statistics(vectors)
        self.assertGreater(values["all"]["linearity_residuals"]["combined_image_minus_weighted_sum"]["relative_l2"],.9)
        self.assertAlmostEqual(values["all"]["cosine"]["flow__total"],1.)
        for value in vectors["flow"].values():value.zero_()
        values=diagnose.gradient_statistics(vectors)
        self.assertIsNone(values["all"]["image_to_flow_ratio"])
        self.assertIsNone(values["all"]["cosine"]["flow__total"])

    def test_parameter_layout_invalid_components_and_failure_cleanup(self):
        model=Toy();groups={"uve":[("p",model.uve)],"lora":[("p",model.lora)]}
        layout=diagnose.parameter_layout(groups);self.assertEqual(layout["uve"]["numel"],2)
        for bad in ({},{"rgb":torch.tensor(.1)},{"rgb":torch.tensor(float("nan"),requires_grad=True),"perceptual":model.uve.sum()}):
            with self.assertRaises(ValueError):diagnose.loss_components(model.uve.sum(),bad)
        with self.assertRaises(ValueError):diagnose.parameter_layout({"a":[("p",model.uve)],"b":[("q",model.uve)]})
        total=model().sum();components={c:total for c in diagnose.COMPONENTS}
        components["weighted_rgb"]=model.uve.sum()*float("nan")
        with self.assertRaises(RuntimeError):diagnose.backward_vectors(components,groups)
        self.assertIsNone(model.uve.grad);self.assertIsNone(model.lora.grad)

    def test_actual_tiny_dit_and_wan_support_five_backwards_after_stream_cache_clear(self):
        from miniworld.miniworld import MiniWorldModel
        from miniworld.vae.wan22_vae import WanVAE_
        from miniworld_conditioned import inject_uve_conditioner,pack_spatial_condition
        from miniworld_lora import inject_attention_lora
        from types import SimpleNamespace
        from test_miniworld_image_auxiliary_training import fixture,TinyMetric
        torch.manual_seed(125)
        net=MiniWorldModel(in_channels=4,hidden_size=32,cond_dim=8,depth=2,num_heads=4,patch_size=1,
            input_size=(2,2),num_frames=3,cond_per_token=True,cond_dropout_prob=0.,adaln_lora_dim=8,use_checkpoint=True)
        with torch.no_grad():
            for name,p in net.named_parameters():
                if "norm" in name and name.endswith("weight"):p.fill_(1)
                else:p.normal_(std=.08)
        uve=inject_uve_conditioner(net,feature_channels=7,bottleneck=8)
        lora=inject_attention_lora(net,rank=8,alpha=8)
        decoder=WanVAE_(dim=4,dec_dim=4,z_dim=4,dim_mult=[1,2,4,4],temperal_downsample=[False,True,True]).eval().requires_grad_(False)
        vae=SimpleNamespace(model=decoder,scale=[torch.zeros(4),torch.ones(4)]);metric=TinyMetric()
        sample,pose,prior=fixture();condition=pack_spatial_condition(pose,torch.randn(1,3,7,2,2),torch.ones(1,3,1,2,2))
        groups={"uve":list(uve.named_parameters()),"lora":list(lora.named_parameters())};before=diagnose.weights_digest(groups)
        original=helper.image_losses
        for step in (1024,1025):
            with diagnose.capture_image_losses() as captured:
                total,metrics=helper.bridge_image_flow_loss(net,sample,condition,18+step,step=step,static_prior=prior,
                    vae=vae,perceptual=metric,device="cpu")
            self.assertIs(helper.image_losses,original);self.assertFalse(hasattr(decoder,"_stream_scale"))
            components=diagnose.loss_components(total,captured)
            self.assertAlmostEqual(float(components["flow"].detach()),metrics["flow_loss"],places=5)
            vectors,_=diagnose.backward_vectors(components,groups);stats=diagnose.gradient_statistics(vectors)
            self.assertTrue(all(stats["all"]["l2_norm"][c]>0 for c in diagnose.COMPONENTS))
            self.assertEqual(diagnose.weights_digest(groups),before)
            self.assertTrue(all(p.grad is None for p in decoder.parameters()));self.assertIsNone(metric.weight.grad)
        self.assertFalse(torch.cuda.is_initialized())

    def test_fixed_steps_and_cli_cannot_request_new_data_partition(self):
        self.assertEqual(diagnose.STEPS,tuple(range(1024,1032)))
        p=diagnose.parser();args=["--data-run","/tmp/d","--parent","/tmp/p","--prior-cache","/tmp/c","--out","/tmp/o"]
        self.assertTrue(p.parse_args(args+["--metadata-only"]).metadata_only)
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):p.parse_args(args+["--partition","test"])


if __name__=="__main__":unittest.main(verbosity=2)
