"""Partition-explicit causal observations and unchanged residual sampler/decode.

A future sealed-test runner must validate its frozen release before loading data.
This module neither opens files nor authorizes release. Explicit dev is retained
only for reference parity; test identities remain test throughout. The numeric
sampler and decode schedule copy the frozen fast helper without global overrides.
"""
from __future__ import annotations

import time
import torch

from benchmark_miniworld_decoder_precision import CheckedVAE, NonfiniteDecodeError, scale_signature
from miniworld_fast_warm_decoder import validate_decoder_precision
from evaluate_miniworld_deterministic_residual import input_hashes
from miniworld_deterministic_residual import deterministic_residual_rollout
from evaluate_miniworld_lora_ablations import OBSERVED_FIELDS
from miniworld_motion_condition import causal_current_speed, condition_for_motion
from evaluate_miniworld_lora_warm_start import convert_output


def observed_input(sample, *, partition, allowed_ids):
    """Select only prediction-time tensors; never enumerate/read label fields."""
    if partition not in ('dev', 'test') or not allowed_ids:
        raise ValueError('Explicit dev/test partition and nonempty planned IDs required')
    if (sample['partition'] != partition or sample['split'] != 'val'
            or sample.get('eval_partition', partition) != partition
            or sample['sample_id'] not in allowed_ids):
        raise ValueError('Sample is outside the explicit planned cohort')
    source = {key: sample[key] for key in OBSERVED_FIELDS}
    causal_current_speed(source)
    return source


def build_condition(sample, *, partition, allowed_ids, device='cuda'):
    source = observed_input(sample, partition=partition, allowed_ids=allowed_ids)
    return condition_for_motion(source, rollout_frames=3, fps=10., units_per_meter=.01,
        feature_mode='correct', device=device)


def current_rgb(sample, *, partition, allowed_ids):
    """Read only RGB index zero; never pass the label clip to inference."""
    observed_input(sample, partition=partition, allowed_ids=allowed_ids)
    frame = sample['rgb'][0]
    if not isinstance(frame, torch.Tensor) or frame.dtype != torch.uint8 or tuple(frame.shape) != (256,448,3):
        raise ValueError('Expected current uint8 256x448 RGB observation')
    return frame.detach().clone()


@torch.inference_mode()
def generate_partitioned_residual(engine, source, condition, prior, *, decoder_vae, partition, allowed_ids, device='cuda'):
    """Return uint8 RGB, FP32 latents and synchronized timing/causal metadata.

As in the original residual evaluator, both DiT calls precede VAE decoding.
The measured interval includes begin/reset, two decode steps, end, and raw
finite-check GPU reductions. Prior/seed/UVE encoders, hashes/validation, CPU
finite-count reads, RGB conversion/transfer, compile and merge setup are outside.
"""
    source = observed_input(source, partition=partition, allowed_ids=allowed_ids)
    seed = source['initial_latent'].to(device)
    device = seed.device
    if engine.model.net.training: raise ValueError('Use an eval-mode denoiser')
    for value, shape in ((seed,(1,48,1,16,28)), (condition,(1,3,1105,16,28)), (prior,(1,48,3,16,28))):
        if (not isinstance(value,torch.Tensor) or tuple(value.shape)!=shape
                or value.device!=device or value.dtype!=torch.float32 or not torch.isfinite(value).all()):
            raise ValueError('Require finite original FP32 causal seed/condition/prior on one device')
    precision = validate_decoder_precision(engine.vae, decoder_vae, device)
    before = input_hashes(seed, condition, prior)
    from miniworld.vae.codec import StreamingVAEDecoder
    checked = CheckedVAE(decoder_vae, device.type)
    decoder = StreamingVAEDecoder(checked)
    synchronize = torch.cuda.synchronize if device.type=='cuda' else lambda: None
    pieces, chunks, ready = [], [], []
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
    synchronize(); started = time.perf_counter()
    latents, diagnostics = deterministic_residual_rollout(engine.model.net, source['initial_latent'], condition, prior, device=device, time=.5)
    synchronize(); model_seconds = time.perf_counter()-started
    stream_began = False
    try:
        decoder.begin(); stream_began = True
        for chunk in (latents[:,:,:2], latents[:,:,2:]):
            synchronize(); began = time.perf_counter()
            pieces.append(decoder.step(chunk.float()))
            synchronize(); now = time.perf_counter()
            chunks.append(now-began); ready.append(now-started)
    finally:
        try: decoder.end()
        finally:
            if not stream_began or hasattr(decoder_vae.model,'_stream_scale'):
                decoder_vae.decode_stream_end()
    synchronize(); elapsed = time.perf_counter()-started
    peak = torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None
    counts = [int(v.item()) for v in checked.counts]
    timing = {'generation_seconds':elapsed, 'model_seconds':model_seconds,
        'decode_seconds':sum(chunks), 'decode_chunk_seconds':chunks,
        'first_four_future_ready_seconds':ready[0], 'second_four_future_interval_seconds':ready[1]-ready[0],
        'full_eight_future_ready_seconds':ready[1], 'peak_cuda_allocated_bytes':peak,
        'decode_begin_reset_included':True, 'decode_end_included':True,
        'finite_check_gpu_reduction_included':device.type=='cuda', 'finite_check_cpu_read_included':False,
        'rgb_conversion_and_cpu_transfer_included':False, 'causal_encoders_included':False,
        'input_hash_and_precision_validation_included':False}
    if len(counts)!=2: raise ValueError('Expected two checked decode chunks')
    if any(counts): raise NonfiniteDecodeError(counts,timing)
    prediction, raw = convert_output(pieces,latents)
    if before!=input_hashes(seed,condition,prior) or not torch.equal(latents[:,:,:1],seed):
        raise ValueError('Residual rollout changed fixed causal observations')
    if scale_signature(decoder_vae)!=precision['scale']:
        raise ValueError('Original FP32 normalization changed')
    return prediction,raw,{**before,**diagnostics,**timing,
        'nonfinite_raw_elements_per_chunk':counts,'vae_dtype':'bfloat16','sampling_steps':None,'cfg':1.,
        'decoder_precision':precision,'compiled_by_helper':False,'attention_merged_by_helper':False,
        'timing_schedule':'Both full-prefix DiT calls finish before checked streaming VAE2+1 decode',
        'limitation':'Caller must bind fresh decoder checkpoint, compile/merge contexts and setup; paired GPU numerical, quality and latency verification is still required'}
