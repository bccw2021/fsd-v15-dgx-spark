"""Experimental explicit-step warm sampling with a separate BF16 streaming VAE.

No model loading, prior encoding, compilation, attention merge or metric scoring
happens here. The caller owns fresh_vae(CASES[2]) provenance and any surrounding
fused_rms_silu / merged_attention_inference contexts. Runtime precision checks
cannot prove checkpoint provenance or generation quality/latency equivalence.
"""
from __future__ import annotations

from contextlib import nullcontext
from numbers import Integral
import time

import torch

from benchmark_miniworld_decoder_precision import CheckedVAE, NonfiniteDecodeError, scale_signature
from evaluate_miniworld_lora_ablations import observed_input, condition_hashes
from evaluate_miniworld_lora_speed import stream_timing
from evaluate_miniworld_lora_warm_start import initialization_hashes, convert_output
from miniworld_causal_warm_start import sample_causal_warm_start

ALLOWED_STEPS = (1, 2, 4, 8)


def validate_decoder_precision(reference_vae, decoder_vae, device):
    """Validate CASES[2] layout/dtypes and exact original FP32 normalization."""
    device = torch.device(device)
    if decoder_vae is reference_vae or decoder_vae.model is reference_vae.model:
        raise ValueError("Supply an independent decoder, preserving the original FP32 VAE")
    if reference_vae.dtype != torch.float32 or decoder_vae.dtype != torch.bfloat16:
        raise ValueError("Require original FP32 VAE reference and BF16 decoder autocast")
    if any(v.is_floating_point() and v.dtype != torch.float32
           for v in (*reference_vae.model.parameters(), *reference_vae.model.buffers())):
        raise ValueError("Reference VAE must retain its actual original FP32 parameters/buffers")
    if decoder_vae.model.training or hasattr(decoder_vae.model, "_stream_scale"):
        raise ValueError("Decoder must be in eval mode with no active stream")
    parameters = list(decoder_vae.model.parameters())
    if not parameters or any(p.dtype != torch.bfloat16 or p.device != device or p.requires_grad for p in parameters):
        raise ValueError("Decoder parameters must be frozen BF16 on the selected device")
    if any(v.device != device or (v.is_floating_point() and v.dtype != torch.bfloat16)
           for v in decoder_vae.model.buffers()):
        raise ValueError("Decoder floating buffers must remain BF16 on the selected device")
    convs = [m for m in decoder_vae.model.modules() if isinstance(m, torch.nn.Conv3d)]
    if not convs or any(not m.weight.is_contiguous(memory_format=torch.channels_last_3d) for m in convs):
        raise ValueError("Every decoder Conv3d weight must use channels_last_3d")
    for vae in (reference_vae, decoder_vae):
        if (not isinstance(vae.scale, (tuple, list)) or len(vae.scale) != 2
                or any(not isinstance(v, torch.Tensor) or v.dtype != torch.float32
                       or v.requires_grad or not torch.isfinite(v).all() for v in vae.scale)
                or torch.any(vae.scale[1] == 0)):
            raise ValueError("Require frozen finite original FP32 scale with nonzero divisor")
    if any(v.device != device for v in decoder_vae.scale):
        raise ValueError("Decoder scale must be on the selected device")
    reference_scale = scale_signature(reference_vae)
    if scale_signature(decoder_vae) != reference_scale:
        raise ValueError("Decoder normalization changed from the original FP32 VAE")
    return {"weights":"all_bf16", "autocast_dtype":"torch.bfloat16", "channels_last_3d":True,
        "conv3d_modules":len(convs), "scale":reference_scale,
        "checkpoint_provenance":"Caller must bind original checkpoint and fresh_vae(CASES[2]) loading; helper checks precision/layout/scale only"}


@torch.inference_mode()
def generate_fast_warm(engine, source, condition, noise, prior, t0, *, steps,
                       decoder_vae, device="cuda"):
    """Use explicit causal inputs and a separate decoder; CPU exists for mock tests.

    Synchronized timing includes sampling, streaming step/end and pre-clamp
    finite-check reductions. It excludes begin/reset, input/precision hashes,
    prior/seed/UVE encoding, compilation/merge setup, CPU scalar reads and RGB
    conversion/transfers. It does not silently compile, merge or change weights.
    """
    if isinstance(steps, bool) or not isinstance(steps, Integral) or steps not in ALLOWED_STEPS:
        raise ValueError("steps must be one of1/2/4/8")
    source = observed_input(source)
    device = torch.device(device)
    seed = source["initial_latent"].to(device)
    device = seed.device  # Resolve an unindexed CUDA request to the actual device.
    if engine.model.net.training:
        raise ValueError("Caller must set the existing denoiser to eval mode")
    if tuple(seed.shape) != (1,48,1,16,28) or seed.dtype != torch.float32 or not torch.isfinite(seed).all():
        raise ValueError("Use the independent original FP32 observed seed")
    for value, shape in ((condition,(1,3,1105,16,28)),(noise,(1,48,3,16,28)),(prior,(1,48,3,16,28))):
        if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape
                or value.dtype != torch.float32 or value.device != device or not torch.isfinite(value).all()):
            raise ValueError("Condition, Gaussian and supplied causal prior must keep FP32 shape/device/finite values")
    precision = validate_decoder_precision(engine.vae, decoder_vae, device)
    hashes = initialization_hashes(seed, noise, prior, t0)
    condition_before = condition_hashes(condition)
    from miniworld.vae.codec import StreamingVAEDecoder
    checked = CheckedVAE(decoder_vae, device.type)
    decoder = StreamingVAEDecoder(checked)
    pieces, chunks, ready, sampler_chunks = [], [], [], []
    synchronize = torch.cuda.synchronize if device.type == "cuda" else lambda: None

    def on_chunk(latent, record):
        synchronize(); began = time.perf_counter()
        pieces.append(decoder.step(latent.float()))
        synchronize(); now = time.perf_counter()
        chunks.append(now-began); ready.append(now-started)
        sampler_chunks.append(record["chunk_seconds"])

    stream_began = False
    try:
        decoder.begin(); stream_began = True
        if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
        synchronize(); started = time.perf_counter()
        autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
        with autocast:
            result = sample_causal_warm_start(engine.model.net, seed, condition,
                gaussian_noise=noise, static_prior=prior, start_noise_time=t0, steps=int(steps),
                cfg_scale=1., chunk_size=2, timestep_shift=engine.model.timestep_shift, on_chunk=on_chunk)
    finally:
        try:
            decoder.end()
        finally:
            # begin() may fail after the VAE has created caches, before the
            # StreamingVAEDecoder marks itself active. Also retry partial end.
            if not stream_began or hasattr(decoder_vae.model, "_stream_scale"):
                decoder_vae.decode_stream_end()
    synchronize(); elapsed = time.perf_counter()-started
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    timing = {**stream_timing(elapsed,chunks,ready,sampler_chunks),
        "finite_check_reduction_included":True,
        "finite_check_gpu_reduction_included":device.type == "cuda",
        "finite_check_cpu_read_included":False, "rgb_conversion_and_cpu_transfer_included":False,
        "decode_begin_reset_included":False, "decode_end_included":True,
        "prior_encoder_cost_included":False, "seed_uve_encoder_cost_included":False,
        "input_hash_and_precision_validation_included":False}
    counts = [int(value.item()) for value in checked.counts]
    if len(counts) != 2: raise ValueError("Expected two checked decode chunks")
    if any(counts): raise NonfiniteDecodeError(counts,timing)
    prediction, latent_array = convert_output(pieces,result.latents)
    if hashes != initialization_hashes(seed,noise,prior,t0) or condition_before != condition_hashes(condition):
        raise ValueError("Sampler changed fixed seed/noise/prior/condition inputs")
    if not torch.equal(result.latents[:,:,:1],seed):
        raise ValueError("Sampler replaced the independent observed seed")
    if scale_signature(decoder_vae) != precision["scale"]:
        raise ValueError("Decoder changed the original FP32 latent normalization")
    return prediction,latent_array,{**timing,**hashes,**condition_before,
        "nonfinite_raw_elements_per_chunk":counts,"peak_cuda_allocated_bytes":peak,
        "start_noise_time":t0,"sampling_steps":int(steps),"cfg":1.,"vae_dtype":"bfloat16",
        "decoder_precision":precision,"sampler":result.metadata,"device":str(device),
        "compiled_by_helper":False,"attention_merged_by_helper":False,
        "external_transformations":"Caller must separately record surrounding compile/merge contexts and setup costs",
        "generation_quality_and_latency_validated":False,
        "limitation":"New explicit-step/BF16 decoder configuration needs paired GPU numerical and latency evaluation; helper does not claim original FP32 quality or speed equivalence"}
