"""Real small Wan CPU values/cache/alias checks; no CUDA or timing claim."""
from pathlib import Path
import sys
from types import MethodType
import unittest
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'source/MiniWorld')]
from miniworld.vae.wan22_vae import WanVAE_,Up_ResidualBlock
from miniworld_vae_clone_elision import elide_up_residual_input_clones,_tensors,_methods
from benchmark_miniworld_decoder_rms_compile import fused_rms_silu


def tiny():
    torch.manual_seed(17)
    return WanVAE_(dim=4,dec_dim=4,z_dim=2,dim_mult=[1,2,4,4],num_res_blocks=0,
        temperal_downsample=[False,True,True],dropout=.25).eval().requires_grad_(False)


def run_stream(model,z,chunks):
    model.decode_stream_begin([0,1]);outputs=[];caches=[];start=0
    try:
        for length in chunks:
            outputs.append(model.decode_stream_step(z[:,:,start:start+length]));start+=length
            caches.append([x.clone() if isinstance(x,torch.Tensor) else x for x in model._feat_map])
    finally:model.decode_stream_end()
    return torch.cat(outputs,2),caches


class CloneElisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def assert_caches(self,a,b):
        self.assertEqual(len(a),len(b))
        for left,right in zip(a,b):
            self.assertEqual(len(left),len(right))
            for x,y in zip(left,right):
                if isinstance(x,torch.Tensor):
                    self.assertEqual(x.dtype,y.dtype);self.assertEqual(x.shape,y.shape)
                    self.assertTrue(torch.equal(x,y))
                else:self.assertEqual(x,y)

    def test_actual_stream_raw_and_every_cache_bitexact_across_modes(self):
        for dtype,inference in ((torch.float32,False),(torch.bfloat16,True)):
            model=tiny().to(dtype=dtype)
            if dtype==torch.bfloat16:
                torch.nn.utils.convert_conv3d_weight_memory_format(model,torch.channels_last_3d)
            z=torch.randn(1,2,3,2,3);original_z=z.clone();version=z._version
            before=_tensors(model);methods=_methods(model.decoder)
            context=torch.inference_mode if inference else torch.no_grad
            with context(),torch.autocast('cpu',dtype=torch.bfloat16,enabled=dtype==torch.bfloat16):
                for chunks in ((1,1,1),(2,1),(3,)):
                    expected,cache=run_stream(model,z,chunks);rng=torch.get_rng_state().clone()
                    with elide_up_residual_input_clones(model) as info:actual,actual_cache=run_stream(model,z,chunks)
                    self.assertTrue(torch.equal(expected,actual));self.assertGreater(torch.count_nonzero(actual),0)
                    self.assert_caches(cache,actual_cache)
                    self.assertEqual(info['calls'],12);self.assertGreater(info['elided_clones'],0)
                    self.assertEqual(info['calls'],info['elided_clones']+info['fallback_calls'])
                    self.assertGreater(info['elided_input_bytes'],0);self.assertTrue(info['restored'])
                    self.assertTrue(info['model_tensors_unchanged']);self.assertTrue(info['module_forwards_restored'])
                    self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            self.assertEqual(_tensors(model),before);self.assertEqual(_methods(model.decoder),methods)
            self.assertTrue(torch.equal(z,original_z));self.assertEqual(z._version,version)
            self.assertFalse(hasattr(model,'_stream_scale'));self.assertTrue(all(x is None for x in model._feat_map))

    def test_contiguous_channels_last_and_non_dense_fallback_keep_input(self):
        model=tiny();block=model.decoder.upsamples[-1];channels=block.upsamples[0].in_dim
        inputs=[torch.randn(1,channels,2,4,6),torch.randn(1,channels,2,4,6).contiguous(memory_format=torch.channels_last_3d),
            torch.randn(1,channels,2,8,12)[:,:,:,::2,::2]]
        with torch.no_grad():
            for i,x in enumerate(inputs):
                before=x.clone();stride=x.stride();version=x._version;expected=block(x)
                with elide_up_residual_input_clones(model) as info:actual=block(x)
                self.assertTrue(torch.equal(actual,expected));self.assertTrue(torch.equal(x,before))
                self.assertEqual(x.stride(),stride);self.assertEqual(x._version,version)
                self.assertEqual(info['fallback_calls'],int(i==2));self.assertEqual(info['elided_clones'],int(i!=2))
                self.assertNotEqual(actual.data_ptr(),x.data_ptr())

    def test_official_fused_rms_silu_is_explicitly_compatible(self):
        model=tiny();z=torch.randn(1,2,3,2,3)
        pairs=13 # Two middle residuals, four one-residual Up blocks, final head.
        with torch.no_grad(),fused_rms_silu(model,compiler=lambda f,**kwargs:f,expected_pairs=pairs):
            expected,caches=run_stream(model,z,(2,1))
            with self.assertRaises(ValueError):
                with elide_up_residual_input_clones(model):pass
            methods=_methods(model.decoder)
            with elide_up_residual_input_clones(model,allow_fused_rms_silu=True) as info:
                actual,actual_caches=run_stream(model,z,(2,1))
            self.assertTrue(torch.equal(actual,expected));self.assert_caches(caches,actual_caches)
            self.assertEqual(_methods(model.decoder),methods);self.assertTrue(info['restored'])

    def test_grad_training_hooks_inplace_unknown_override_and_nested_rejected(self):
        model=tiny();z=torch.randn(1,2,1,2,3,requires_grad=True)
        with elide_up_residual_input_clones(model):
            with self.assertRaisesRegex(ValueError,'inference-only'):run_stream(model,z,(1,))
            with self.assertRaises(ValueError):
                with elide_up_residual_input_clones(model):pass
        for invalid in ('training','requires_grad','inplace','hook','override'):
            model=tiny();block=model.decoder.upsamples[0];handle=None
            if invalid=='training':model.train()
            if invalid=='requires_grad':next(model.parameters()).requires_grad_(True)
            if invalid=='inplace':block.upsamples[0].residual[1].inplace=True
            if invalid=='hook':handle=block.register_forward_pre_hook(lambda m,args:None)
            if invalid=='override':block.forward=MethodType(lambda self,*a,**k:a[0],block)
            try:
                with self.subTest(invalid=invalid),self.assertRaises(ValueError):
                    with elide_up_residual_input_clones(model):pass
            finally:
                if handle:handle.remove()

    def test_exception_existing_official_override_and_mutation_restore(self):
        model=tiny();block=model.decoder.upsamples[0]
        block.forward=MethodType(Up_ResidualBlock.forward,block);previous=block.__dict__['forward']
        before=_methods(model.decoder)
        with self.assertRaisesRegex(RuntimeError,'intentional'):
            with elide_up_residual_input_clones(model) as info:raise RuntimeError('intentional')
        self.assertIs(block.__dict__['forward'],previous);self.assertEqual(_methods(model.decoder),before)
        self.assertTrue(info['restored'])
        with self.assertRaisesRegex(RuntimeError,'mutation'):
            with elide_up_residual_input_clones(model) as info:
                with torch.no_grad():next(model.parameters()).add_(1)
        self.assertIs(block.__dict__['forward'],previous);self.assertTrue(info['restored'])
        self.assertFalse(info['model_tensors_unchanged']);self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':unittest.main(verbosity=2)
