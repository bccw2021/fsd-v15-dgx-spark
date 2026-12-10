"""Temporary, separate merged attention weights for inference experiments.

The trained LoRA wrappers and original backbone tensors are never edited.
Separate FP32 affine layers are installed only inside the context and all
original modules are restored, including on exceptions. This changes BF16
rounding: it is a speed candidate requiring paired image-quality measurement,
not an exact replacement for the frozen unmerged evaluation.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch
from torch import nn

from miniworld_lora import LoRALinear


@contextmanager
def merged_attention_inference(net):
    """Yield a temporary merged model's metadata; preserve training state.

    Caller must enter no_grad/inference_mode and set net.eval(). No forward is
    performed here. Construction disables autocast and uses IEEE FP32 matmul
    for B@A, restoring the caller's CUDA precision setting before yielding.
    The context must be used by one owner while that model is idle elsewhere.
    """
    if net.training or torch.is_grad_enabled():
        raise ValueError("Merged attention is inference-only: use eval and no_grad")
    if not hasattr(net, "blocks") or not len(net.blocks):
        raise ValueError("Require a nonempty MiniWorld block list")
    originals = []
    for index, block in enumerate(net.blocks):
        for field in ("qkv", "proj"):
            module = getattr(block.attn, field)
            if not isinstance(module, LoRALinear) or module.merged:
                raise ValueError("Every attention qkv/proj must be unmerged LoRA")
            values = [module.weight, module.lora.A, module.lora.B]
            if module.bias is not None:
                values.append(module.bias)
            if any(p.dtype != torch.float32 or p.device != module.weight.device
                   or not torch.isfinite(p).all() for p in values):
                raise ValueError("Require finite FP32 affine and LoRA weights on one device")
            originals.append((f"blocks.{index}.attn.{field}", block.attn, field, module))
    if len({id(module) for _, _, _, module in originals}) != len(originals):
        raise ValueError("Attention modules must not be aliased across targets")

    # Create every replacement before installing any of them. A construction
    # error leaves the original model intact and restores global precision.
    replacements = []
    old_precision = torch.backends.cuda.matmul.fp32_precision
    try:
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        for name, attention, field, original in originals:
            with torch.autocast(original.weight.device.type, enabled=False):
                delta = original.lora.B @ original.lora.A
                weight = original.weight + delta * original.lora.scaling
                if not torch.isfinite(weight).all():
                    raise ValueError("Nonfinite merged attention weight")
            # Meta construction consumes no random numbers, preserving caller
            # RNG state even when this is used between evaluation arms.
            merged = nn.Linear(original.in_features, original.out_features,
                               bias=original.bias is not None, device="meta")
            merged.weight = nn.Parameter(weight, requires_grad=False)
            if original.bias is not None:
                merged.bias = nn.Parameter(original.bias.detach().clone(), requires_grad=False)
            merged.eval()
            replacements.append((name, attention, field, original, merged))
    finally:
        torch.backends.cuda.matmul.fp32_precision = old_precision

    installed = []
    try:
        for name, attention, field, original, merged in replacements:
            setattr(attention, field, merged)
            installed.append((attention, field, original))
        yield {"schema": "miniworld-separate-merged-attention-inference-v1",
               "targets": [name for name, *_ in replacements],
               "count": len(replacements), "construction_precision": "IEEE FP32",
               "additional_weight_bytes": sum(m.weight.numel()*m.weight.element_size()
                   + (0 if m.bias is None else m.bias.numel()*m.bias.element_size())
                   for *_, m in replacements),
               "original_parameters_mutated": False,
               "rounding_equivalent_under_bf16_autocast": False}
    finally:
        for attention, field, original in reversed(installed):
            setattr(attention, field, original)
