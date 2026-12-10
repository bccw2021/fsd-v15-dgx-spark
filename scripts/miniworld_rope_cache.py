"""Temporary exact-table reuse for MiniWorld's two-frame inference prefix.

The three-frame table is originally constructed on the CPU, while the variable
two-frame table is reconstructed on the model device. Never slice the former
to replace the latter. This context calls the original two-frame implementation
once on that same device, then reuses only those exact returned tensors.
No weights, arithmetic, RoPE forward, attention mask or prefix schedule changes.
"""
from __future__ import annotations
from contextlib import contextmanager
from types import MethodType
import torch


def _tensor_identity(module):
    return tuple((kind, name, id(value), value._version, tuple(value.shape), str(value.dtype), str(value.device))
        for kind, values in (('parameter', module.named_parameters()), ('buffer', module.named_buffers()))
        for name, value in values)


def _device(device, source):
    value = torch.device(device)
    if value.type == 'cuda' and value.index is None:
        if source.type != 'cuda' or source.index is None:
            raise ValueError('An unindexed CUDA device needs existing CUDA RoPE buffers')
        value = source
    return value


@contextmanager
def cached_two_frame_rope(net, *, device=None):
    """Yield serializable counters; restore the exact previous method on exit.

    Enter only for an immutable eval-mode MiniWorld with its original three-frame
    geometry. The cache key is exactly (num_frames=2, source device,start_frame=0).
    Every other key delegates to the original method, including the three-frame
    built-in buffer path. Construction belongs to setup/cold timing, not steady
    generation timing. The caller must perform actual GPU output parity before
    adopting this optimization. This context itself never initializes CUDA.
    """
    if net.training: raise ValueError('Inference cache requires eval-mode model')
    rope = net.feat_rope
    required = ('base_freqs_t', 'base_freqs_h', 'base_freqs_w', 'freqs_cos', 'freqs_sin',
        '_num_frames', 'frame_height', 'frame_width', 'dim', '_get_freqs')
    if any(not hasattr(rope, name) for name in required) or rope._num_frames != 3:
        raise ValueError('Expected original three-frame MiniWorld rotary embedding')
    source_device = rope.base_freqs_t.device
    target_device = _device(source_device if device is None else device, source_device)
    if target_device != source_device or any(v.device != source_device for _, v in rope.named_buffers()):
        raise ValueError('Reuse must be constructed on the unchanged RoPE buffer device')
    original = rope._get_freqs
    if getattr(getattr(original, '__func__', original), '_two_frame_cache_context', False):
        raise ValueError('Nested caches are not supported')
    before = _tensor_identity(net)
    geometry = (rope._num_frames, rope.frame_height, rope.frame_width, rope.dim)
    had_override = '_get_freqs' in rope.__dict__; prior_override = rope.__dict__.get('_get_freqs')
    build_autocast_enabled = torch.is_autocast_enabled(target_device.type)
    build_autocast_dtype = str(torch.get_autocast_dtype(target_device.type))
    # Retain the original returned tensors and their original dtype/rounding.
    # Normal tensors retain version counters even if the surrounding caller is
    # inference_mode; no operation here requires or records autograd gradients.
    with torch.inference_mode(False), torch.no_grad():
        cached = original(2, target_device, start_frame=0)
    if (not isinstance(cached, (tuple, list)) or len(cached) != 2
            or any(not isinstance(v, torch.Tensor) or v.shape != (2*rope.frame_height*rope.frame_width, rope.dim)
                or v.device != target_device or v.dtype != rope.base_freqs_t.dtype or v.requires_grad for v in cached)):
        raise ValueError('Original two-frame table has unexpected shape/device/dtype')
    table_versions = tuple((id(v), v._version) for v in cached)
    metadata = {'schema': 'miniworld-two-frame-rope-cache-v1', 'device': str(target_device),
        'cache_key': {'num_frames': 2, 'start_frame': 0, 'device': str(target_device)},
        'shape': list(cached[0].shape), 'dtype': str(cached[0].dtype),
        'cache_bytes': sum(v.numel()*v.element_size() for v in cached),
        'table_build_autocast_enabled': build_autocast_enabled,
        'table_build_autocast_dtype': build_autocast_dtype,
        'original_two_frame_build_calls': 1, 'cache_hits': 0, 'delegated_calls': 0,
        'table_source': 'Actual original _get_freqs(2,same device,start_frame=0); never a three-frame slice',
        'three_frame_table_replaced': False, 'parameters_or_buffers_replaced': False,
        'restored': False, 'model_tensors_unchanged': False, 'cached_tables_unchanged': False,
        'gpu_parity_or_speed_verified': False,
        'autocast_scope': 'Construction inherits caller autocast context; actual CUDA BF16 rollout parity still required'}

    def get_freqs(self, num_frames, request_device, start_frame=0):
        requested = torch.device(request_device)
        if requested.type == 'cuda' and requested.index is None and source_device.type == 'cuda':
            requested = source_device
        if num_frames == 2 and start_frame == 0 and requested == target_device:
            metadata['cache_hits'] += 1
            return cached
        metadata['delegated_calls'] += 1
        return original(num_frames, request_device, start_frame=start_frame)

    get_freqs._two_frame_cache_context = True
    try:
        rope._get_freqs = MethodType(get_freqs, rope)
        yield metadata
    finally:
        if had_override: rope._get_freqs = prior_override
        else: del rope._get_freqs
        metadata['restored'] = ('_get_freqs' in rope.__dict__) is had_override and (
            not had_override or rope.__dict__['_get_freqs'] is prior_override)
        metadata['model_tensors_unchanged'] = _tensor_identity(net) == before and (
            rope._num_frames, rope.frame_height, rope.frame_width, rope.dim) == geometry
        metadata['cached_tables_unchanged'] = tuple((id(v), v._version) for v in cached) == table_versions
        if not all(metadata[k] for k in ('restored', 'model_tensors_unchanged', 'cached_tables_unchanged')):
            raise RuntimeError('RoPE context state/table mutation detected after method restoration')
