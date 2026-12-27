"""CPU shape, state and arithmetic tests only. GPU equivalence needs real replays."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import wan
from V3 import codec


def cpu_encode(m, frames):
    return m.single_encode(frames.permute(1,0,2,3)[None].contiguous().bfloat16(),'cpu')


def cpu_decode(m, z):
    video = m.single_decode(z.contiguous().bfloat16(),'cpu')
    return ((video[0].permute(1,2,3,0).float()+1)*127.5).round().byte().contiguous().numpy()


class WanTests(unittest.TestCase):
    def setUp(self):
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        # Use the pinned implementation at low channel count for CPU checks.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            with torch.device('meta'):
                m = wan.vae.WanVideoVAE()
            m.model = wan.vae.VideoVAE_(dim=8,z_dim=16)
            m.scale = [torch.linspace(-.2,.1,16),torch.linspace(.7,1.3,16)]
            self.vae = m.bfloat16().eval().requires_grad_(False)
            self.frames = torch.rand(9,3,16,32)*2-1
        self.host = SimpleNamespace(ctx=SimpleNamespace(engine=SimpleNamespace(vae=self.vae)))
        self.enterContext(patch.object(codec,'encode',cpu_encode))
        self.enterContext(patch.object(codec,'decode',cpu_decode))

    def test_stream_order_and_replay(self):
        z = cpu_encode(self.vae,self.frames)
        original = cpu_decode(self.vae,z)
        for mode in ('base','split','fast','pad'):
            with self.subTest(mode=mode):
                publication = []
                info = {}
                with wan.apply(self.host,mode,info,lambda i,x:publication.append((i,x))):
                    state = codec.encode(self.vae,self.frames)
                    rgb = codec.decode(self.vae,state)
                self.assertTrue(torch.equal(z,state))
                np.testing.assert_array_equal(rgb,original)
                self.assertEqual([i for i,x in publication],[1,5])
                np.testing.assert_array_equal(np.concatenate([x for i,x in publication]),original[1:])
                self.assertLessEqual(info['first4_s'],info['decode_s'])
                self.assertEqual(len(info['chunks_s']),1 if mode=='base' else 3)
                self.assertIs(codec.decode,cpu_decode)
                self.assertTrue(all(x is None for x in self.vae.model._feat_map))

    def test_callback_early_and_no_future_dependency(self):
        z = cpu_encode(self.vae,self.frames)
        original = cpu_decode(self.vae,z)
        z[:,:,2].neg_()
        count = []
        handle = self.vae.model.decoder.register_forward_hook(lambda *args:count.append(1))
        self.addCleanup(handle.remove)
        errors = []
        def publish(i,x):
            if i==1:
                self.assertEqual(len(count),2)
                np.testing.assert_array_equal(x,original[1:5])
            x.fill(0)
            errors.append(i)
        with wan.apply(self.host,'fast',{},publish):
            rgb = codec.decode(self.vae,z)
        self.assertEqual(errors,[1,5])
        np.testing.assert_array_equal(rgb,cpu_decode(self.vae,z))
        self.assertFalse(np.array_equal(rgb[5:],original[5:]))

    def test_restore_after_exception(self):
        z = cpu_encode(self.vae,self.frames)
        original = cpu_decode(self.vae,z)
        layer = self.vae.model.decoder.conv1
        saved = layer.forward
        def fail(*args):
            raise RuntimeError('consumer failed')
        with self.assertRaisesRegex(RuntimeError,'consumer failed'):
            with wan.apply(self.host,'fast',{},fail):
                codec.decode(self.vae,z)
        self.assertIs(codec.decode,cpu_decode)
        self.assertIs(codec.encode,cpu_encode)
        self.assertEqual(saved,layer.forward)
        np.testing.assert_array_equal(cpu_decode(self.vae,z),original)

    def test_wrong_shape_mode_training(self):
        with self.assertRaises(ValueError):
            with wan.apply(self.host,'split',{}):
                codec.decode(self.vae,torch.empty(1,16,4,2,4))
        with self.assertRaises(ValueError):
            with wan.apply(self.host,'unknown',{}):pass
        self.vae.train()
        with self.assertRaises(ValueError):
            with wan.apply(self.host,'fast',{}):pass

if __name__=='__main__':unittest.main()
