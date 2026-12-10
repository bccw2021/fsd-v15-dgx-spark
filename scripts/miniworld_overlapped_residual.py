"""Contingent two-stream residual inference; no measured speed claim.

The first generated latent is decoded while the second DiT forward runs.
Only the execution schedule changes relative to the explicit BF16 residual
helper. The caller must verify actual GPU latent/RGB parity, finite output,
repetition stability, and synchronized wall latency before selecting this path.
No weights, compilation settings, Gaussian noise, or target data are introduced.
"""
from __future__ import annotations

import time
import torch

from benchmark_miniworld_decoder_precision import CheckedVAE, NonfiniteDecodeError, scale_signature
from miniworld_fast_warm_decoder import validate_decoder_precision
from miniworld_deterministic_residual import _inputs, _predict_slot, LOSS_KIND
from evaluate_miniworld_deterministic_residual import input_hashes
from evaluate_miniworld_lora_ablations import observed_input
from evaluate_miniworld_lora_warm_start import convert_output


def _end_decode(decoder, vae):
    """Clear partially initialized codec state even if its wrapper end fails."""
    try:
        decoder.end()
    finally:
        if hasattr(vae.model, '_stream_scale'):
            vae.decode_stream_end()


@torch.inference_mode()
def generate_overlapped_residual(engine, source, condition, prior, *, decoder_vae):
    """Return RGB, latents, and measured two-stream execution evidence.

The wall interval includes both DiT calls, decoder begin/reset/end, dependency
waits, and finite-check GPU reductions. It excludes stream creation, input
hash/precision checks, CPU finite-count reads, RGB conversion/transfer, and all
causal encoders. GPU event intervals are supplementary and may overlap; they
must not be added to estimate wall latency. The decoder stream has no shared
mutable modules with the DiT. All cross-stream inputs stay live until a final
device synchronization; wait_stream establishes producer dependencies.
"""
    source = observed_input(source)
    net = engine.model.net
    seed = source['initial_latent'].to('cuda')
    device = seed.device
    if net.training:
        raise ValueError('Use an eval-mode denoiser')
    for value, shape in ((seed, (1,48,1,16,28)), (condition, (1,3,1105,16,28)),
                         (prior, (1,48,3,16,28))):
        if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape
                or value.device != device or value.dtype != torch.float32
                or not torch.isfinite(value).all()):
            raise ValueError('Require original finite FP32 causal tensors on one CUDA device')
    precision = validate_decoder_precision(engine.vae, decoder_vae, device)
    before = input_hashes(seed, condition, prior)
    from miniworld.vae.codec import StreamingVAEDecoder
    checked = CheckedVAE(decoder_vae, 'cuda')
    decoder = StreamingVAEDecoder(checked)
    model_stream = torch.cuda.current_stream(device)
    decode_stream = torch.cuda.Stream(device=device)
    event = lambda: torch.cuda.Event(enable_timing=True)
    start_event, finish_event = event(), event()
    model_begin, model_end = [event(), event()], [event(), event()]
    decode_begin, decode_end = [event(), event()], [event(), event()]
    pieces = []
    # Explicit references survive until both streams finish, including failure.
    observed = cond = active_prior = first = second = first_chunk = latents = None
    stream_began = False
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    start_event.record(model_stream)
    try:
        # Same active-prefix finite checks as the original full-prefix rollout.
        observed, cond, active_prior = _inputs(seed, condition, prior, 2, device)
        model_begin[0].record(model_stream)
        first, _ = _predict_slot(net, observed, observed[:,:,:0], active_prior[:,:,:1], cond[:,:2])
        model_end[0].record(model_stream)
        first_chunk = torch.cat((observed, first), dim=2)

        # Decode seed+G1 in a distinct stream. G1 is the only model dependency.
        decode_stream.wait_stream(model_stream)
        with torch.cuda.stream(decode_stream):
            decoder.begin(); stream_began = True
            decode_begin[0].record(decode_stream)
            pieces.append(decoder.step(first_chunk))
            decode_end[0].record(decode_stream)

        # No dependency on VAE output; the clean prefix is exactly generated G1.
        model_begin[1].record(model_stream)
        second, _ = _predict_slot(net, observed, first, active_prior[:,:,1:], cond)
        model_end[1].record(model_stream)
        latents = torch.cat((observed, first, second), dim=2)
        decode_stream.wait_stream(model_stream)
        with torch.cuda.stream(decode_stream):
            decode_begin[1].record(decode_stream)
            pieces.append(decoder.step(second))
            decode_end[1].record(decode_stream)
            _end_decode(decoder, decoder_vae); stream_began = False
        model_stream.wait_stream(decode_stream)
        finish_event.record(model_stream)
    finally:
        # Also synchronize outstanding consumers before exceptional cleanup.
        try:
            torch.cuda.synchronize(device)
        finally:
            if stream_began or hasattr(decoder_vae.model, '_stream_scale'):
                with torch.cuda.stream(decode_stream):
                    _end_decode(decoder, decoder_vae)
                torch.cuda.synchronize(device)
    elapsed = time.perf_counter()-started
    counts = [int(value.item()) for value in checked.counts]
    timing = {
        'generation_seconds': elapsed,
        'gpu_span_seconds': start_event.elapsed_time(finish_event)/1000,
        'model_gpu_seconds': [a.elapsed_time(b)/1000 for a,b in zip(model_begin, model_end)],
        'decode_gpu_seconds': [a.elapsed_time(b)/1000 for a,b in zip(decode_begin, decode_end)],
        'first_four_future_ready_gpu_seconds': start_event.elapsed_time(decode_end[0])/1000,
        'full_eight_future_ready_gpu_seconds': start_event.elapsed_time(decode_end[1])/1000,
        'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(device),
        'decode_begin_reset_included': True, 'decode_end_included': True,
        'finite_check_gpu_reduction_included': True, 'finite_check_cpu_read_included': False,
        'rgb_conversion_and_cpu_transfer_included': False, 'causal_encoders_included': False,
        'stream_creation_included': False, 'input_hash_and_precision_validation_included': False,
        'event_interval_warning': 'GPU intervals can overlap; synchronized generation_seconds is the wall measurement',
    }
    if len(counts) != 2:
        raise ValueError('Expected two checked decode chunks')
    if any(counts):
        raise NonfiniteDecodeError(counts, timing)
    prediction, raw = convert_output(pieces, latents)
    if before != input_hashes(seed, condition, prior) or not torch.equal(latents[:,:,:1], seed):
        raise ValueError('Overlapped rollout changed causal inputs or independent observed seed')
    if scale_signature(decoder_vae) != precision['scale']:
        raise ValueError('Original FP32 normalization changed')
    return prediction, raw, {
        **before, **timing, 'prediction_kind': LOSS_KIND, 'time': .5,
        'model_forward_calls': 2, 'gaussian_noise_used': False, 'teacher_prefix': False,
        'nonfinite_raw_elements_per_chunk': counts, 'vae_dtype': 'bfloat16',
        'decoder_precision': precision, 'compiled_by_helper': False,
        'attention_merged_by_helper': False,
        'timing_schedule': 'Decode seed+G1 concurrently with second full-prefix DiT; decode G2 after both dependencies',
        'quality_and_speed_verified': False,
        'limitation': 'Requires actual GPU parity, finite-output, repeated-output and latency validation; no acceptance claim',
    }
