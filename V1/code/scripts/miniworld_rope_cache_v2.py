"""Lazy RoPE reuse in the exact first real inference-call precision context.

The failed eager v1 cache remains untouched. Nothing is built on entry: the
original method's first actual return is retained, without changing autocast,
inference mode, dtype, math flags or the call arguments. Only same-context
two-frame tables on this particular rotary object may be reused.
"""
from __future__ import annotations

from contextlib import contextmanager
from types import MethodType
import torch


def _tensor_identity(module):
    return tuple((kind, name, id(value), value._version, tuple(value.shape), str(value.dtype), str(value.device))
        for kind, values in (('parameter', module.named_parameters()), ('buffer', module.named_buffers()))
        for name, value in values)


def precision_context(device):
    """Read settings only; do not initialize CUDA or change the active context."""
    return {
        'autocast_enabled': torch.is_autocast_enabled(device.type),
        'autocast_dtype': str(torch.get_autocast_dtype(device.type)),
        'inference_mode': torch.is_inference_mode_enabled(),
        'grad_enabled': torch.is_grad_enabled(),
        'float32_matmul_precision': torch.get_float32_matmul_precision(),
        'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
        'cuda_matmul_allow_fp16_reduced_precision_reduction': torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        'cuda_matmul_allow_bf16_reduced_precision_reduction': torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
    }


def _version(tensor):
    try:
        return tensor._version
    except RuntimeError:
        if not tensor.is_inference(): raise
        return None


@contextmanager
def cached_two_frame_rope(net, *, device=None):
    """Cache original returns lazily, and restore the exact previous method.

    The cache is inference-only. Gradient-enabled calls and all other frame,
    offset or device keys delegate. Precision-context changes create a separate
    original table, never reuse another context's result. First-miss construction
    and guard-copy costs belong to the first actual call/warmup, not setup.
    """
    if net.training: raise ValueError('Inference cache requires eval-mode model')
    rope = net.feat_rope
    required = ('base_freqs_t', 'base_freqs_h', 'base_freqs_w', 'freqs_cos', 'freqs_sin',
        '_num_frames', 'frame_height', 'frame_width', 'dim', '_get_freqs')
    if any(not hasattr(rope, name) for name in required) or rope._num_frames != 3:
        raise ValueError('Expected original three-frame MiniWorld rotary embedding')
    source_device = rope.base_freqs_t.device
    target_device = torch.device(source_device if device is None else device)
    if target_device.type == 'cuda' and target_device.index is None and source_device.type == 'cuda':
        target_device = source_device
    if target_device != source_device or any(v.device != source_device for _, v in rope.named_buffers()):
        raise ValueError('Reuse requires the unchanged RoPE buffer device')
    original = rope._get_freqs
    if getattr(getattr(original, '__func__', original), '_two_frame_cache_context', False):
        raise ValueError('Nested caches are not supported')
    before = _tensor_identity(net)
    geometry = (rope._num_frames, rope.frame_height, rope.frame_width, rope.dim)
    had_override = '_get_freqs' in rope.__dict__; prior_override = rope.__dict__.get('_get_freqs')
    tables = {}
    metadata = {
        'schema': 'miniworld-two-frame-rope-cache-v2', 'device': str(target_device),
        'construction': 'Lazy first real original call, with unchanged autocast/inference/math context and arguments',
        'setup_build_calls': 0, 'original_two_frame_build_calls': 0,
        'cache_requests': 0, 'cache_hits': 0, 'cache_misses': 0, 'delegated_calls': 0,
        'tables': [], 'cache_bytes': 0, 'guard_copy_bytes': 0,
        'table_source': 'Actual original _get_freqs(2,same device,start_frame=0) first return; never a three-frame slice',
        'three_frame_table_replaced': False, 'parameters_or_buffers_replaced': False,
        'restored': False, 'model_tensors_unchanged': False, 'cached_tables_unchanged': False,
        'gpu_parity_or_speed_verified': False,
        'timing_scope': 'First miss construction and independent immutable guard copies occur inside that real call; no prefill or hidden setup table work',
    }

    def get_freqs(self, num_frames, device, start_frame=0):
        requested = torch.device(device)
        if requested.type == 'cuda' and requested.index is None and source_device.type == 'cuda':
            requested = source_device
        if num_frames != 2 or start_frame != 0 or requested != target_device or torch.is_grad_enabled():
            metadata['delegated_calls'] += 1
            return original(num_frames, device, start_frame=start_frame)
        context = precision_context(requested)
        key = (id(self), num_frames, str(requested), start_frame, *context.items())
        metadata['cache_requests'] += 1
        if key in tables:
            metadata['cache_hits'] += 1
            return tables[key]['values']
        # Crucially do not wrap this call in a different inference/no_grad/
        # autocast scope: it runs exactly where the caller originally built it.
        values = original(num_frames, device, start_frame=start_frame)
        if (not isinstance(values, (tuple, list)) or len(values) != 2
                or any(not isinstance(v, torch.Tensor)
                    or v.shape != (2*rope.frame_height*rope.frame_width, rope.dim)
                    or v.device != requested or not v.is_floating_point() or v.requires_grad for v in values)
                or values[0].dtype != values[1].dtype):
            raise ValueError('Original real-call table has unexpected shape/device/dtype/grad')
        record = {'key': {'rotary_object_id': id(self), 'num_frames': num_frames,
                    'device': str(requested), 'start_frame': start_frame, **context},
            'shape': list(values[0].shape), 'dtype': str(values[0].dtype),
            'returned_inference_tensors': [v.is_inference() for v in values],
            'cache_bytes': sum(v.numel()*v.element_size() for v in values),
            'first_request_index': metadata['cache_requests']}
        # Inference tensors have no version counters. Value copies also guard
        # that case without changing the original return or its context.
        tables[key] = {'values': values, 'versions': [(id(v), _version(v)) for v in values],
            'copies': tuple(v.clone() for v in values)}
        metadata['tables'].append(record)
        metadata['cache_misses'] += 1; metadata['original_two_frame_build_calls'] += 1
        metadata['cache_bytes'] += record['cache_bytes']; metadata['guard_copy_bytes'] += record['cache_bytes']
        return values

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
        metadata['cached_tables_unchanged'] = all(
            [(id(v), _version(v)) for v in item['values']] == item['versions']
            and all(torch.equal(v, copy) for v, copy in zip(item['values'], item['copies']))
            for item in tables.values())
        if not all(metadata[k] for k in ('restored', 'model_tensors_unchanged', 'cached_tables_unchanged')):
            raise RuntimeError('RoPE context state/table mutation detected after method restoration')
