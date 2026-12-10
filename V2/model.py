"""V2 inference, using one causal front-camera feature stream for three consumers."""
from __future__ import annotations
from collections import Counter
from contextlib import ExitStack
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
nav_site = ROOT/'.venvs/navdp/lib/python3.12/site-packages'
if nav_site.is_dir():
    sys.path.append(str(nav_site))

from depthpro2_streaming_uve import _load_upstream, _full_precision, IMAGENET_MEAN, IMAGENET_STD
from miniworld_conditioned import inject_uve_conditioner, pack_spatial_condition
from miniworld_motion_condition import causal_current_speed, forward_w2c_poses
from miniworld_runtime import BASE, VAE, setup, load_model, sha256
from miniworld_sequential import sample_sequential
from .seed_mapper import load_seed_mapper

MOTION = ROOT/'runs/miniworld-motion-20261207/training/checkpoint-1000.pt'
DEPTH_DIR = ROOT/'Depth Pro 2/models/DepthPro2-S'


def fingerprint(tensor):
    return hashlib.sha256(tensor.detach().float().contiguous().cpu().numpy().tobytes()).hexdigest()


def history_groups(anchor):
    if anchor < 36 or anchor % 2:
        raise ValueError('Cutoff must be an even source frame >= 36')
    return [list(range(end-6, end+1, 2)) for end in range(anchor-30, anchor+1, 10)]


class SharedEncoder:
    def __init__(self, device):
        self.device = torch.device(device)
        depth, self.new_cache = _load_upstream(DEPTH_DIR)
        self.encoder = depth.encoder.to(self.device).eval().requires_grad_(False)
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1,3,1,1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1,3,1,1)
        self.calls = 0

    def encode_group(self, frames):
        cache = self.new_cache(4)
        for row in frames:
            rgb = torch.as_tensor(row['rgb'], device=self.device)
            if rgb.dtype != torch.uint8 or tuple(rgb.shape) != (256,448,3):
                raise ValueError('Expected one 256x448 front-view RGB observation')
            x = rgb.permute(2,0,1)[None].float() / 255.
            with _full_precision(self.device):
                taps, grid = self.encoder.encode((x-self.mean)/self.std, cache)
            self.calls += 1
        if len(taps) != 4 or tuple(grid) != (16,28):
            raise RuntimeError('Unexpected Depth Pro 2-S tap geometry')
        feature = taps[-1].transpose(1,2).reshape(1,384,16,28)
        if not torch.isfinite(feature).all():
            raise RuntimeError('Nonfinite visual features')
        return feature


def build_condition(feature, row):
    from miniworld.conditioning.poses import downsample_poses_to_latent, compute_ray_encoding
    # Only the speed observed at the cutoff extrapolates camera translation.
    raw_pose = forward_w2c_poses(row['intrinsic'], height=256, width=448, raw_frames=9,
                                 fps=10., speed_mps=row['speed_mps'], units_per_meter=.01, device=feature.device)
    pose = downsample_poses_to_latent(raw_pose, 3)
    rays = compute_ray_encoding(pose, 16, 28, freq=15, normalize_trans=False)
    visual = feature[:, None].expand(-1,3,-1,-1,-1)
    mask = visual.new_ones(1,3,1,16,28)
    return pack_spatial_condition(rays, visual, mask)


def validate_history(groups, rows):
    ids = [i for group in groups for i in group]
    if set(rows) != set(ids) or any(rows[i]['frame_index'] != i for i in ids):
        raise ValueError('Incomplete or misidentified window')
    if len({(rows[i]['route'], rows[i]['clip']) for i in ids}) != 1:
        raise ValueError('History crosses a clip boundary')
    times = np.asarray([rows[i]['timestamp_s'] for i in ids], dtype=np.float64)
    if np.any(np.abs(np.diff(times) - np.diff(ids)*.05) > .035):
        raise ValueError('Discontinuous frame times')
    causal_current_speed(dict(history_timestamp_s=times, cutoff_timestamp_s=times[-1],
                              history_speed_timestamp_s=[rows[i]['speed_timestamp_s'] for i in ids],
                              history_speed_mps=[rows[i]['speed_mps'] for i in ids]))


class SharedModel:
    def __init__(self):
        from .shared_driver import SharedDriver
        setup()
        from miniworld.vae.codec import load_wan22_vae
        self.encoder = SharedEncoder('cuda')
        self.mapper = load_seed_mapper('cuda')
        self.driver = SharedDriver(device='cuda')
        self.denoiser, self.model_info = load_model(3, 256, 448, checkpointing=False)
        self.adapter = inject_uve_conditioner(self.denoiser)
        motion = torch.load(MOTION, map_location='cpu', weights_only=True)
        if motion['step'] != 1000 or motion['config']['base_sha256'] != sha256(BASE):
            raise ValueError('Mismatched MiniWorld and motion adapter')
        self.adapter.load_state_dict(motion['adapter'], strict=True)
        self.denoiser.eval().requires_grad_(False)
        self.vae = load_wan22_vae({'vae_checkpoint':str(VAE)})

    def generate(self, start, condition, noise):
        from miniworld.vae.codec import StreamingVAEDecoder
        decoder = StreamingVAEDecoder(self.vae)
        decoded = []
        decoder.begin()
        try:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                result = sample_sequential(self.denoiser.net, start, condition, steps=8, chunk_size=2,
                                           timestep_shift=self.denoiser.timestep_shift, cfg_scale=1.,
                                           noise=noise, on_chunk=lambda z, rec: decoded.append(decoder.step(z)))
        finally:
            decoder.end()
        rgb = torch.cat(decoded, dim=2)[0].permute(1,2,3,0)
        if rgb.shape != (9,256,448,3) or not torch.isfinite(rgb).all() or not torch.isfinite(result.latents).all():
            raise RuntimeError('Invalid decoded RGB or latents')
        return ((rgb.clamp(-1,1)+1)*127.5).round().byte().cpu().numpy(), result.metadata

    @torch.inference_mode()
    def predict(self, rows, anchor, seed=17, with_reference=False):
        groups = history_groups(anchor)
        validate_history(groups, rows)
        last = rows[anchor]
        torch.cuda.synchronize()
        started = time.perf_counter()
        features, endpoint_calls = [], []
        for group in groups:
            features.append(self.encoder.encode_group([rows[i] for i in group]))
            endpoint_calls.append(self.encoder.calls)
        feature = features[-1]
        digest = fingerprint(feature)
        endpoints = [rows[group[-1]] for group in groups]
        timestamps = [r['timestamp_s'] for r in endpoints]
        speeds = [r['speed_mps'] for r in endpoints]
        can_times = [r['speed_timestamp_s'] for r in endpoints]
        driver = self.driver.predict(features, timestamps, speeds, seed=seed, speed_timestamps=can_times)
        if driver['meta']['anchor_data_ptr'] != feature.data_ptr() or driver['meta']['anchor_sha256'] != digest:
            raise RuntimeError('Driving input does not match the actual cutoff encoder output')
        driver.update(history_timestamp_s=timestamps, history_speed_mps=speeds, history_speed_timestamp_s=can_times)

        hits = Counter()
        def mapper_input(module, args):
            if args[0] is not feature:
                raise RuntimeError('Mapper received a different tensor')
            hits['mapper'] += 1

        def check_adapter(module, args):
            visual, mask = args
            if not torch.equal(visual, feature[:,None].expand_as(visual)) or not torch.all(mask == 1):
                raise RuntimeError('Spatial condition differs from observed F')
            hits['adapter'] += 1

        def block_check(index):
            def check(module, args):
                if args[3] is None or not args[3].numel():
                    raise RuntimeError('MiniWorld block missing pose/visual modulation')
                hits[f'block_{index}'] += 1
            return check

        def deny_encode(*args):
            raise RuntimeError('Wan RGB encoding on the V2 primary path is forbidden')

        with ExitStack() as stack:
            for module, check in [(self.vae.model.encoder,deny_encode), (self.mapper,mapper_input),
                                  (self.adapter,check_adapter), *((b,block_check(i)) for i,b in enumerate(self.denoiser.net.blocks))]:
                stack.callback(module.register_forward_pre_hook(check).remove)
            start = self.mapper(feature)
            condition = build_condition(feature, last)
            noise = torch.randn((1,48,3,16,28), generator=torch.Generator(device='cuda').manual_seed(seed), device='cuda')
            prediction, sampling = self.generate(start, condition, noise)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        calls = sampling['model_forward_calls']
        blocks = [hits[f'block_{i}'] for i in range(len(self.denoiser.net.blocks))]
        if hits['adapter'] != calls or hits['mapper'] != 1 or any(n != calls for n in blocks):
            raise RuntimeError('Missing observed condition or block invocation')
        trace = dict(endpoint_encode_calls=endpoint_calls, encoding_calls_in_window=16, anchor_encode_call=endpoint_calls[-1],
                     anchor_feature_shape=list(feature.shape), anchor_sha256=digest, driver_input_sha256=driver['meta']['anchor_sha256'],
                     mapper_same_tensor=True, mapper_calls=hits['mapper'], adapter_verified_calls=hits['adapter'],
                     per_block_condition_calls=blocks, wan_rgb_encoder_calls_primary=0,
                     wan_rgb_encoder_guard='pre-hook rejects RGB encoder invocation during mapping and video rollout')
        arrays = dict(prediction=prediction, anchor_rgb=last['rgb'])
        meta = dict(driver=driver, shared_feature_trace=trace, sampling=sampling,
                    seed=seed, noise_sha256=fingerprint(noise), condition_sha256=fingerprint(condition),
                    predicted_seed_sha256=fingerprint(start), primary_compute_seconds=elapsed)
        if with_reference:
            # This offline control starts only after prediction has been materialized on CPU.
            rgb = torch.as_tensor(last['rgb'], device='cuda').permute(2,0,1)[None,:,None].float()/127.5-1
            with torch.autocast('cuda', enabled=False):
                teacher_start = self.vae.encode(rgb)
            arrays['teacher'], _ = self.generate(teacher_start, condition, noise)
            meta['control'] = dict(input='current observed RGB only', changes='start latent only',
                                   reference_seed_sha256=fingerprint(teacher_start),
                                   seed_mse=(start-teacher_start).square().mean().item())
        return arrays, meta
