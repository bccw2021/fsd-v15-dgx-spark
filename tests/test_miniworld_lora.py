"""CPU zero-identity, gradients, compact restore and shared KV/full LoRA tests."""
from __future__ import annotations
import copy
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"scripts"),str(ROOT/"source/MiniWorld")]
import torch
from miniworld.miniworld import MiniWorldModel
from miniworld_conditioned import inject_uve_conditioner, pack_spatial_condition
from miniworld_lora import inject_attention_lora, LoRALinear, attention_lora_parameter_estimate
from miniworld_causal_training import matched_flow_loss


def model():
    torch.manual_seed(321)
    net=MiniWorldModel(in_channels=4,hidden_size=32,cond_dim=8,depth=2,num_heads=4,patch_size=1,
        input_size=(2,3),num_frames=3,cond_per_token=True,cond_dropout_prob=0.,adaln_lora_dim=8)
    with torch.no_grad():
        for name,p in net.named_parameters():
            if "norm" in name and name.endswith("weight"):p.fill_(1)
            else:p.normal_(std=.08)
    return net


def tensors():
    g=torch.Generator().manual_seed(811)
    return torch.randn(1,4,3,2,3,generator=g),torch.tensor([[0.,.4,.8]]),torch.randn(1,3,8,2,3,generator=g)


class LoRATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_zero_initialization_preserves_base_values_names_objects_and_outputs(self):
        net=model().eval(); before={k:v.clone() for k,v in net.state_dict().items()}
        original=dict(net.named_parameters()); x,t,c=tensors()
        expected=net(x,t,c,temporal_causal=True,chunk_size=2)
        adapter=inject_attention_lora(net,rank=8)
        actual=net(x,t,c,temporal_causal=True,chunk_size=2)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        after=net.state_dict()
        for key,value in before.items():torch.testing.assert_close(after[key],value,rtol=0,atol=0)
        params=dict(net.named_parameters())
        for name,p in original.items():self.assertIs(params[name],p);self.assertFalse(p.requires_grad)
        self.assertEqual(adapter.parameter_count(),6*32*8*2)
        self.assertEqual(adapter.parameter_count(),sum(p.numel() for p in net.parameters() if p.requires_grad))
        self.assertTrue(all(isinstance(b.attn.qkv,LoRALinear) and isinstance(b.attn.proj,LoRALinear) for b in net.blocks))
        self.assertFalse(adapter.merged)
        with self.assertRaisesRegex(ValueError,"already installed"):inject_attention_lora(net)

    def test_autocast_zero_delta_keeps_BF16_output_identity(self):
        net=model().eval();x,t,c=tensors()
        with torch.no_grad(),torch.autocast("cpu",dtype=torch.bfloat16):
            expected=net(x,t,c,temporal_causal=True,chunk_size=2)
        inject_attention_lora(net,rank=8)
        with torch.no_grad(),torch.autocast("cpu",dtype=torch.bfloat16):
            actual=net(x,t,c,temporal_causal=True,chunk_size=2)
        self.assertEqual(actual.dtype,expected.dtype)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)

    def test_gradient_training_keeps_all_base_weights_unchanged_and_preserves_UVE_trainability(self):
        net=model();net.use_checkpoint=True
        uve=inject_uve_conditioner(net,feature_channels=7,bottleneck=8)
        adapter=inject_attention_lora(net,rank=8)
        self.assertTrue(all(p.requires_grad for p in uve.parameters()))
        before={name:p.detach().clone() for name,p in net.named_parameters() if not p.requires_grad}
        x,t,pose=tensors(); cond=pack_spatial_condition(pose,torch.randn(1,3,7,2,3),torch.ones(1,3,1,2,3))
        optimizer=torch.optim.AdamW([*uve.parameters(),*adapter.parameters()],lr=1e-3)
        sample={"target_latents":x,"initial_latent":x[:,:,:1]}
        for task in (0,1):
            optimizer.zero_grad(set_to_none=True)
            loss=matched_flow_loss(net,sample,cond,17,task,device="cpu");loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in adapter.parameters()))
            self.assertGreater(sum(float(delta.B.grad.abs().sum()) for delta in adapter.adapters.values()),0)
            optimizer.step()
        self.assertGreater(sum(float(delta.A.grad.abs().sum()) for delta in adapter.adapters.values()),0)
        for name,p in net.named_parameters():
            if name in before:
                self.assertIsNone(p.grad);torch.testing.assert_close(p,before[name],rtol=0,atol=0)

    def test_compact_checkpoint_and_optimizer_roundtrip_preserve_shared_parameters(self):
        net=model();adapter=inject_attention_lora(net,rank=8,alpha=16)
        opt=torch.optim.AdamW(adapter.parameters(),lr=1e-3)
        x,t,c=tensors(); net(x,t,c,temporal_causal=True,chunk_size=2).square().mean().backward();opt.step()
        state=adapter.state_dict()
        self.assertIn("_extra_state",state)
        self.assertFalse(any(key.endswith("weight") or key.endswith("bias") for key in state))
        restored=model();other=inject_attention_lora(restored,rank=8,alpha=16)
        otheropt=torch.optim.AdamW(other.parameters(),lr=1e-3)
        with tempfile.TemporaryDirectory() as folder:
            file=Path(folder)/"adapter.pt";torch.save({"adapter":state,"optimizer":opt.state_dict()},file)
            saved=torch.load(file,weights_only=True);other.load_state_dict(saved["adapter"]);otheropt.load_state_dict(saved["optimizer"])
        self.assertEqual(len(opt.state),len(otheropt.state))
        for i,block in enumerate(restored.blocks):
            self.assertIs(block.attn.qkv.lora,other.adapters[f"target_{2*i:03d}"])
        torch.testing.assert_close(restored(x,t,c,temporal_causal=True,chunk_size=2),net(x,t,c,temporal_causal=True,chunk_size=2),rtol=0,atol=0)
        wrong=inject_attention_lora(model(),rank=16)
        with self.assertRaisesRegex(ValueError,"configuration"):wrong.load_state_dict(state)
        with self.assertRaisesRegex(ValueError,"assign=False"):other.load_state_dict(state,assign=True)

    def test_nonzero_adapter_is_used_identically_by_full_and_cached_prefixes(self):
        net=model().eval();x,t,c=tensors();base=net(x,t,c,temporal_causal=True,chunk_size=2)
        adapter=inject_attention_lora(net,rank=8)
        with torch.no_grad():
            for delta in adapter.adapters.values():delta.B.normal_(std=.03)
            full=net(x,t,c,temporal_causal=True,chunk_size=2)
            first,kv=net.forward_with_cache(x[:,:,:2],t[:,:2],c[:,:2],chunk_size=2,return_kv=True)
            second,_=net.forward_with_cache(x[:,:,2:],t[:,2:],c[:,2:],chunk_size=2,past_kv_list=kv,current_position_offset=2)
        self.assertGreater(float((full-base).detach().abs().max()),1e-6)
        torch.testing.assert_close(first,full[:,:,:2],rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(second,full[:,:,2:],rtol=1e-5,atol=1e-6)

    def test_budget_and_invalid_configuration(self):
        self.assertEqual(attention_lora_parameter_estimate(rank=8)["parameters"],1548288)
        self.assertEqual(attention_lora_parameter_estimate(rank=16)["fp32_training_state_bytes"],49545216)
        for rank in (0,-1,True,1.5):
            with self.assertRaises(ValueError):inject_attention_lora(model(),rank=rank)
        for alpha in (0,-1,float("nan"),float("inf")):
            with self.assertRaises(ValueError):inject_attention_lora(model(),alpha=alpha)


if __name__=="__main__":unittest.main(verbosity=2)
