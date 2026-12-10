"""Unmerged attention LoRA for the existing pinned MiniWorld backbone.

The original qkv/proj weight and bias parameter names and tensor objects are
retained. New low-rank deltas begin at exactly zero. Both ordinary and cached
MiniWorld forwards call these same linears; no hooks or upstream edits are used.
"""
from __future__ import annotations

import math
from numbers import Integral
import torch
from torch import Tensor, nn
from torch.nn import functional as F


class LowRankDelta(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int, alpha: float,
                 *, device=None, dtype=None):
        super().__init__()
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / rank
        self.A = nn.Parameter(torch.empty(rank, in_features, device=device, dtype=dtype))
        self.B = nn.Parameter(torch.zeros(out_features, rank, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, value: Tensor) -> Tensor:
        return F.linear(F.linear(value, self.A), self.B) * self.scaling


class LoRALinear(nn.Module):
    """Original frozen affine transform plus a trainable, unmerged delta."""
    def __init__(self, original: nn.Linear, delta: LowRankDelta):
        super().__init__()
        self.in_features = original.in_features
        self.out_features = original.out_features
        self.weight = original.weight
        self.bias = original.bias
        self.weight.requires_grad_(False)
        if self.bias is not None: self.bias.requires_grad_(False)
        self.lora = delta
        self.merged = False

    def forward(self, value: Tensor) -> Tensor:
        base = F.linear(value, self.weight, self.bias)
        # Match the base compute dtype under autocast, including a zero delta.
        return base + self.lora(value).to(base.dtype)


class AttentionLoRA(nn.Module):
    """Compact adapter parameter/checkpoint handle, excluding all base weights.

    The same delta modules are referenced by this handle and the wrapped model.
    Optimizers should receive ``adapter.parameters()`` plus the UVE adapter's
    parameters. ``state_dict()`` contains only LoRA tensors and its contract.
    """
    def __init__(self, rank, alpha, targets):
        super().__init__()
        self.adapters = nn.ModuleDict()
        self.rank = rank
        self.alpha = float(alpha)
        self.targets = list(targets)
        self.merged = False

    def configuration(self):
        return {"schema": "miniworld-attention-lora-v1", "rank": self.rank, "alpha": self.alpha,
                "scaling": self.alpha / self.rank, "targets": self.targets,
                "dropout": 0., "merged": False, "base_weights_mutated": False,
                "initialization": "A=Kaiming uniform; B=zero",
                "state_policy": "Unmerged only; retain original frozen base weights"}

    def get_extra_state(self):
        return self.configuration()

    def set_extra_state(self, state):
        if state != self.configuration():
            raise ValueError("LoRA checkpoint configuration differs from the installed adapters")

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if state_dict.get("_extra_state") != self.configuration():
            raise ValueError("LoRA checkpoint configuration differs from the installed adapters")
        # assign=True would break shared parameter identity between handles and
        # the wrapped linears/optimizer; ordinary in-place loading is required.
        if assign:
            raise ValueError("LoRA state loading must preserve shared parameter identity; assign=False required")
        return super().load_state_dict(state_dict, strict=strict, assign=False)

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())


def inject_attention_lora(denoiser_or_net, rank=8, alpha=None, freeze_base=True) -> AttentionLoRA:
    """Attach qkv+projection deltas to every existing attention block.

    ``freeze_base`` freezes every existing backbone parameter. If a UVE
    conditioner is already installed, its current requires_grad flags survive;
    it is a separate new adapter rather than a pretrained backbone weight.
    This function intentionally provides no merge operation, so the original
    frozen weight tensors cannot accumulate rounding or merge/unmerge drift.
    """
    if not isinstance(rank, Integral) or isinstance(rank, bool) or rank <= 0:
        raise ValueError("LoRA rank must be a positive integer")
    rank = int(rank); alpha = float(rank if alpha is None else alpha)
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("LoRA alpha must be finite and positive")
    net = getattr(denoiser_or_net, "net", denoiser_or_net)
    if not hasattr(net, "blocks") or not len(net.blocks):
        raise ValueError("Expected a MiniWorld backbone with attention blocks")
    targets = []
    # Validate the complete target set before mutating any modules or flags.
    for index, block in enumerate(net.blocks):
        for field in ("qkv", "proj"):
            original = getattr(block.attn, field)
            if isinstance(original, LoRALinear):
                raise ValueError("Attention LoRA is already installed")
            if not isinstance(original, nn.Linear):
                raise ValueError("Expected an original linear attention projection")
            targets.append((f"blocks.{index}.attn.{field}", block.attn, field, original))
    if freeze_base:
        for name, parameter in net.named_parameters():
            if ".uve_conditioner." not in name:
                parameter.requires_grad_(False)
    adapter = AttentionLoRA(rank, alpha, [name for name, _, _, _ in targets])
    for number, (name, attention, field, original) in enumerate(targets):
        delta = LowRankDelta(original.in_features, original.out_features, rank, alpha,
                             device=original.weight.device, dtype=original.weight.dtype)
        adapter.adapters[f"target_{number:03d}"] = delta
        setattr(attention, field, LoRALinear(original, delta))
    return adapter


def attention_lora_parameter_estimate(hidden_size=1152, blocks=28, rank=8):
    """Analytic FP32 parameter/gradient/Adam-state budget; excludes activations."""
    for value in (hidden_size, blocks, rank):
        if not isinstance(value, Integral) or isinstance(value, bool) or value <= 0:
            raise ValueError("Dimensions and rank must be positive integers")
    # qkv: r*d + 3*d*r; projection: r*d + d*r, six d*r per block.
    parameters = int(6 * hidden_size * rank * blocks)
    return {"hidden_size": int(hidden_size), "blocks": int(blocks), "rank": int(rank),
            "parameters": parameters, "fp32_weights_bytes": 4 * parameters,
            "fp32_gradients_bytes": 4 * parameters, "adam_moments_bytes": 8 * parameters,
            "fp32_training_state_bytes": 16 * parameters,
            "scope": "LoRA weights, gradients and two FP32 Adam moments only; excludes activations, autocast copies, framework overhead and original backbone"}
