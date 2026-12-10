"""Reversible inference-only compilation of the original causal tensor forward.

No data, model weights, generated-prefix logic, decoder, finite checks, RNG,
LoRA merge or RoPE cache is supplied here. The caller owns synchronized GPU
timing and numerical/quality validation. Host dispatch durations below include
lazy compilation but are NOT synchronized GPU latency measurements.
"""
from __future__ import annotations

from contextlib import contextmanager
import time

import torch
import miniworld_deterministic_residual as residual
from miniworld_causal_training import forward_causal_prefix
from miniworld_rope_cache_v2 import precision_context


def _identity(net):
    return tuple((kind, name, id(value), value._version, tuple(value.shape),
                  str(value.dtype), str(value.device))
        for kind, values in (("parameter", net.named_parameters()), ("buffer", net.named_buffers()))
        for name, value in values)


def _graphs():
    return int(torch._dynamo.utils.counters["stats"]["unique_graphs"])


def _validate_net(net):
    from miniworld_lora import LoRALinear
    if any(module.training for module in net.modules()) or net.use_checkpoint:
        raise ValueError("Compilation requires eval mode and use_checkpoint=False")
    if (any(getattr(module, "merged", False) for module in net.modules()) or
            any(not isinstance(getattr(block.attn, name), LoRALinear)
                for block in net.blocks for name in ("qkv", "proj"))):
        raise ValueError("Original unmerged LoRALinear qkv/proj are required")
    rope = net.feat_rope
    from miniworld.miniworld import VisionRotaryEmbeddingFast3D
    if ("_get_freqs" in rope.__dict__ or
            getattr(rope._get_freqs, "__func__", None) is not VisionRotaryEmbeddingFast3D._get_freqs):
        raise ValueError("Use the original RoPE method with all runtime caches disabled")


@contextmanager
def compiled_residual_forward(net, *, backend="inductor"):
    """Compile only ``forward_causal_prefix(net, x, frame_t, condition)``.

    This process-global alias replacement requires exclusive model execution.
    Other networks, gradient-enabled calls and precision-context changes fail
    closed. Normal returns AND exceptions restore the original alias/config.
    Only static 2/3-frame shapes are permitted; each shape's remaining tensor
    metadata is fixed by its first call. The caller must not mutate the model.

    ``backend`` is injectable solely for bounded CPU capture tests; production
    callers use the default Inductor. No graph or kernel cache is cleared.
    """
    _validate_net(net)
    original = residual.forward_causal_prefix
    if original is not forward_causal_prefix:
        raise ValueError("Another causal-forward override is active; nesting is unsupported")
    before = _identity(net)
    metadata = {
        "schema": "miniworld-compiled-residual-forward-v1",
        "backend": backend if isinstance(backend, str) else "injected_cpu_test_backend",
        "compile_configuration": {"fullgraph": True, "dynamic": False,
            "suppress_errors": False, "recompile_limit": 64, "accumulated_recompile_limit": 256},
        "setup_seconds": None, "calls": [], "restored": False,
        "model_tensors_unchanged": False, "precision_context": None,
        "compiled_scope": "Original forward_causal_prefix tensor path only; no finite checks, rollout or decoder compiled",
        "timing_scope": "Host dispatch only; no CUDA synchronization. Caller must measure synchronized cold/steady rollout including unchanged finite checks",
        "graph_counter_scope": "Process-global Dynamo unique_graphs deltas; exclusive execution required",
        "gpu_numerical_or_latency_verified": False, "future_labels_accepted": False,
    }
    signatures = {}

    def pure_forward(x, frame_t, condition):
        return forward_causal_prefix(net, x, frame_t, condition)

    with torch._dynamo.config.patch(suppress_errors=False, recompile_limit=64,
                                    accumulated_recompile_limit=256):
        start = time.perf_counter()
        compiled = torch.compile(pure_forward, backend=backend, fullgraph=True, dynamic=False)
        metadata["setup_seconds"] = time.perf_counter() - start

        def dispatch(actual_net, x, frame_t, condition):
            if actual_net is not net or torch.is_grad_enabled():
                raise ValueError("Compiled residual forward accepts only its bound net with gradients disabled")
            _validate_net(net)
            values = (x, frame_t, condition)
            if any(not isinstance(v, torch.Tensor) for v in values) or x.ndim != 5 or x.shape[2] not in (2, 3):
                raise ValueError("Expected tensor inputs with a 2/3-frame causal prefix")
            context = precision_context(x.device)
            if metadata["precision_context"] is None:
                metadata["precision_context"] = context
            elif context != metadata["precision_context"]:
                raise ValueError("Inference/autocast/math context changed after first compiled call")
            frames = int(x.shape[2])
            signature = tuple((tuple(v.shape), tuple(v.stride()), str(v.dtype), str(v.device)) for v in values)
            first = frames not in signatures
            if not first and signatures[frames] != signature:
                raise ValueError("Tensor metadata changed for a fixed compiled prefix shape")
            signatures[frames] = signature
            record = {"index": len(metadata["calls"]), "frames": frames,
                "first_shape_call": first, "unique_graphs_before": _graphs(),
                "status": "running"}
            metadata["calls"].append(record)
            start = time.perf_counter()
            try:
                result = compiled(x, frame_t, condition)
                record["status"] = "complete"
                return result
            except BaseException as error:
                record["status"] = "failed"
                record["error_type"] = type(error).__name__
                raise
            finally:
                record["host_dispatch_seconds"] = time.perf_counter() - start
                record["unique_graphs_after"] = _graphs()
                record["new_graphs"] = record["unique_graphs_after"] - record["unique_graphs_before"]

        residual.forward_causal_prefix = dispatch
        try:
            yield metadata
        finally:
            residual.forward_causal_prefix = original
            metadata["restored"] = residual.forward_causal_prefix is original
            metadata["model_tensors_unchanged"] = _identity(net) == before
            if not metadata["model_tensors_unchanged"]:
                raise RuntimeError("Model tensor identity/version changed during compiled inference")
