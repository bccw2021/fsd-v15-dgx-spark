"""Independent CPU numerical and causal controls for static-prior starts."""
from __future__ import annotations
import hashlib
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "source/MiniWorld"), str(ROOT / "tests")]
import torch
from miniworld_causal_warm_start import (encode_observed_static_prior,
    sample_causal_warm_start, _ScaledNoiseTimeNet)
from miniworld_sequential_fast import sample_sequential_fast
from test_miniworld_sequential_fast import model, tensors, RecordingNet, semantic_record


@torch.no_grad()
def independent_actual_time_reference(net, observed, condition, gaussian, prior, *, t0, steps, cfg, chunk_size=2):
    """Full-prefix Euler implementation directly in actual tau, without proxy/cache.

    This intentionally does not call any existing sampler or its schedule helper.
    Earlier generated chunks use clean time zero and the observation is clamped.
    """
    values = torch.lerp(prior, gaussian, t0).clone()
    values[:, :, :1] = observed
    linear = torch.arange(steps, -1, -1, dtype=torch.float64) / steps
    actual_times = (t0 * (2.667 * linear / (1 + 1.667 * linear))).to(torch.float32)
    batch = observed.shape[0]
    keep = torch.zeros(batch, dtype=torch.bool); drop = torch.ones(batch, dtype=torch.bool)
    for start in range(0, condition.shape[1], chunk_size):
        end = min(start + chunk_size, condition.shape[1])
        if end <= max(start, 1): continue
        for index in range(steps):
            time = torch.zeros(batch, end, dtype=observed.dtype)
            time[:, start:end] = actual_times[index]
            time[:, 0] = 0
            prediction, _ = net.forward_with_cache(values[:, :, :end], time, condition[:, :end],
                past_kv_list=None, current_position_offset=0, return_kv=False,
                chunk_size=chunk_size, cond_drop=keep)
            if cfg != 1:
                unconditional, _ = net.forward_with_cache(values[:, :, :end], time, condition[:, :end],
                    past_kv_list=None, current_position_offset=0, return_kv=False,
                    chunk_size=chunk_size, cond_drop=drop)
                prediction = unconditional + cfg * (prediction - unconditional)
            delta = (actual_times[index] - actual_times[index+1]).to(observed.dtype)
            values[:, :, start:end] = values[:, :, start:end] + delta * prediction[:, :, start:end]
            values[:, :, :1] = observed
    return values


class FakeVAE:
    def __init__(self, result=None):
        self.model = torch.nn.Linear(1, 1).float().eval().requires_grad_(False)
        self.dtype = torch.float32
        self.scale = [torch.zeros(48), torch.ones(48)]
        self.seen = []
        self.result = result
    def encode(self, video):
        self.seen.append(video.detach().clone())
        if self.result is not None: return self.result
        return torch.zeros(1, 48, (video.shape[2]-1)//4+1, video.shape[3]//16, video.shape[4]//16)


class WarmStartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def assert_exact(self, a, b): torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_t1_real_UVE_LoRA_bitwise_calls_chunks_and_rng_match_fast(self):
        class UnreadablePrior:
            def __getattribute__(self, key): raise AssertionError("t=1 must not inspect a prior")
        for frames in (1, 3, 5):
            for cfg in (1., 1.7):
                for cache in (False, True):
                    with self.subTest(frames=frames, cfg=cfg, cache=cache):
                        seed, gaussian, cond = tensors(frames); net = RecordingNet(model())
                        options = dict(steps=3, cfg_scale=cfg, timestep_shift=2.667, use_cache=cache)
                        before_rng = torch.get_rng_state().clone(); ref_chunks=[]; warm_chunks=[]
                        ref = sample_sequential_fast(net, seed, cond, noise=gaussian,
                            on_chunk=lambda value, record: ref_chunks.append((value.clone(), semantic_record(record))), **options)
                        reference_calls = net.calls; net.calls=[]
                        warm = sample_causal_warm_start(net, seed, cond, gaussian_noise=gaussian,
                            static_prior=UnreadablePrior(), start_noise_time=1.,
                            on_chunk=lambda value, record: warm_chunks.append((value.clone(), semantic_record(record))), **options)
                        self.assert_exact(warm.latents, ref.latents); self.assert_exact(torch.get_rng_state(), before_rng)
                        self.assertEqual(len(reference_calls), len(net.calls))
                        for left, right in zip(reference_calls, net.calls):
                            for key in ("x", "t", "y", "drop"): self.assert_exact(left[key], right[key])
                            self.assertEqual((left["offset"], left["return_kv"]), (right["offset"], right["return_kv"]))
                            if left["past"] is None: self.assertIsNone(right["past"])
                            else:
                                for lkv, rkv in zip(left["past"], right["past"]):
                                    for l, r in zip(lkv, rkv): self.assert_exact(l, r)
                        for left, right in zip(ref_chunks, warm_chunks):
                            self.assert_exact(left[0], right[0]); self.assertEqual(left[1], right[1])
                        self.assertTrue(warm.metadata["equivalent_to_original_gaussian_sampler"])

    def test_low_start_times_match_independent_actual_tau_full_prefix_reference(self):
        for t0 in (.25, .5, .75):
            for cfg in (1., 1.7):
                for cache in (False, True):
                    with self.subTest(t0=t0, cfg=cfg, cache=cache):
                        seed, gaussian, cond = tensors(5)
                        prior = torch.randn(gaussian.shape, generator=torch.Generator().manual_seed(410))
                        prior[:, :, :1] = 999  # The prior must never replace the observation.
                        originals = [v.clone() for v in (seed, gaussian, cond, prior)]
                        net = RecordingNet(model())
                        expected = independent_actual_time_reference(net.net, seed, cond, gaussian, prior,
                            t0=t0, steps=4, cfg=cfg)
                        rng = torch.get_rng_state().clone(); chunks=[]
                        actual = sample_causal_warm_start(net, seed, cond, gaussian_noise=gaussian,
                            static_prior=prior, start_noise_time=t0, steps=4, cfg_scale=cfg,
                            timestep_shift=2.667, use_cache=cache,
                            on_chunk=lambda value, record: chunks.append((value.clone(), record)))
                        torch.testing.assert_close(actual.latents, expected, rtol=2e-5, atol=2e-6)
                        self.assert_exact(actual.latents[:, :, :1], seed)
                        self.assert_exact(chunks[0][0][:, :, :1], seed)
                        self.assert_exact(torch.get_rng_state(), rng)
                        self.assertEqual(max(float(call["t"].max()) for call in net.calls), t0)
                        for call in net.calls:
                            self.assertGreaterEqual(float(call["t"].min()), 0.)
                            if call["return_kv"]: self.assert_exact(call["t"], torch.zeros_like(call["t"]))
                            if call["offset"] == 0:
                                self.assert_exact(call["t"][:, :1], torch.zeros_like(call["t"][:, :1]))
                                self.assert_exact(call["x"][:, :, :1], seed)
                            count=call["y"].shape[1]; offset=call["offset"]
                            self.assert_exact(call["y"], cond[:, offset:offset+count])
                            if not cache and not call["return_kv"]:
                                # All entries before the current chunk are clean context.
                                start=((count-1)//2)*2
                                if start: self.assert_exact(call["t"][:, :start], torch.zeros_like(call["t"][:, :start]))
                        for value, original in zip((seed, gaussian, cond, prior), originals): self.assert_exact(value, original)

    def test_proxy_scales_only_velocity_and_actual_time_never_KV(self):
        sentinel = [(torch.tensor([7.]), torch.tensor([11.]))]
        class Net:
            training = False
            def forward_with_cache(self, x, time, condition, **kwargs):
                self.call=(x, time, condition, kwargs)
                return torch.full_like(x, 8.), sentinel
        net=Net(); proxy=_ScaledNoiseTimeNet(net, .25)
        x=torch.ones(1,2,3,1,1); time=torch.tensor([[0.,1.,.5]]); cond=torch.ones(1,3,2,1,1)
        past=object(); output, kv=proxy.forward_with_cache(x,time,cond,past_kv_list=past,return_kv=True)
        self.assertIs(kv,sentinel); self.assertIs(kv[0][0],sentinel[0][0]); self.assertIs(net.call[3]["past_kv_list"],past)
        self.assertIs(net.call[0],x); self.assertIs(net.call[2],cond)
        self.assert_exact(net.call[1],torch.tensor([[0.,.25,.125]]));self.assert_exact(output,torch.full_like(x,2.))
        self.assertFalse(proxy.training);net.training=True;self.assertTrue(proxy.training)

    def test_prior_encoder_accepts_one_observation_repeats_nine_and_normalizes_exactly(self):
        vae=FakeVAE(); frame=(torch.arange(16*32*3).reshape(16,32,3)%256).to(torch.uint8)
        original=frame.clone(); rng=torch.get_rng_state().clone()
        latent, meta=encode_observed_static_prior(vae,frame,device="cpu")
        self.assertEqual(len(vae.seen),1);video=vae.seen[0]
        self.assertEqual(tuple(video.shape),(1,3,9,16,32));self.assertEqual(video.dtype,torch.float32)
        expected=frame.permute(2,0,1).float()/127.5-1
        for i in range(9):self.assert_exact(video[0,:,i],expected)
        self.assert_exact(frame,original);self.assert_exact(torch.get_rng_state(),rng)
        self.assertEqual(tuple(latent.shape),(1,48,3,1,2));self.assertFalse(latent.requires_grad)
        self.assertEqual(meta["observed_rgb_sha256"],hashlib.sha256(frame.numpy().tobytes()).hexdigest())
        self.assertEqual((meta["repeated_raw_frames"],meta["latent_frames"]),(9,3))

    def test_prior_rejects_video_float_RGB_geometry_and_invalid_latent_frame_count(self):
        frame=torch.zeros(16,32,3,dtype=torch.uint8)
        for value in (frame[None].repeat(9,1,1,1),frame.float(),frame.permute(2,0,1),frame[:15],frame.numpy()):
            vae=FakeVAE()
            with self.subTest(shape=getattr(value,"shape",None)),self.assertRaises(ValueError):encode_observed_static_prior(vae,value,device="cpu")
            self.assertEqual(vae.seen,[])
        for n in (0,-1,1.5):
            with self.assertRaises(ValueError):encode_observed_static_prior(FakeVAE(),frame,latent_frames=n,device="cpu")

    def test_prior_rejects_changed_precision_normalization_and_active_decoder_before_encode(self):
        frame=torch.zeros(16,32,3,dtype=torch.uint8)
        for change in (lambda v:setattr(v,"dtype",torch.bfloat16),lambda v:v.model.to(torch.float64),
            lambda v:setattr(v,"scale",[torch.zeros(48,dtype=torch.bfloat16),torch.ones(48)]),
            lambda v:setattr(v.model,"_stream_scale",v.scale)):
            vae=FakeVAE();change(vae)
            with self.assertRaises(ValueError):encode_observed_static_prior(vae,frame,device="cpu")
            self.assertEqual(vae.seen,[])

    def test_prior_rejects_nonfinite_or_wrong_shape_encoder_output(self):
        frame=torch.zeros(16,32,3,dtype=torch.uint8)
        for result in (torch.full((1,48,3,1,2),float("nan")),torch.full((1,48,3,1,2),float("inf")),torch.zeros(1,48,2,1,2)):
            with self.assertRaises(ValueError):encode_observed_static_prior(FakeVAE(result),frame,device="cpu")

    def test_sampling_rejects_invalid_times_noise_prior_and_rng_overrides(self):
        seed,noise,cond=tensors(3);net=model();prior=torch.zeros_like(noise)
        defaults=dict(gaussian_noise=noise,static_prior=prior,start_noise_time=.5,steps=2)
        for options in ({"start_noise_time":0},{"start_noise_time":-1},{"start_noise_time":1.1},
            {"start_noise_time":float("nan")},{"gaussian_noise":noise[:,:,:2]},
            {"gaussian_noise":torch.full_like(noise,float("nan"))},{"static_prior":None},
            {"static_prior":prior[:,:,:2]},{"static_prior":torch.full_like(prior,float("inf"))},
            {"noise":noise},{"generator":torch.Generator()}):
            with self.subTest(options=list(options)),self.assertRaises(ValueError):
                sample_causal_warm_start(net,seed,cond,**{**defaults,**options})
        with self.assertRaisesRegex(ValueError,"eval"):sample_causal_warm_start(net.train(),seed,cond,**defaults)


if __name__=="__main__":unittest.main(verbosity=2)
