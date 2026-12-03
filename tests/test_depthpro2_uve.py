"""Independent upstream equivalence, isolation, shared decoding and gradients."""
import json
from pathlib import Path
import sys
import time
import unittest

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.depthpro2_uve import DepthPro2UVE, MultiCameraDepthPro2UVE
from scripts.navdp_intern_data import letterbox, save_json

OUTPUT = ROOT/'runs/depthpro2-uve-20261203'
RESULTS = {}


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        torch.manual_seed(17)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        cls.uve = DepthPro2UVE().cuda().eval()
        files = [ROOT/'runs/data-audit-20261201/intern-sample.jpg', *sorted((ROOT/'samples/surround').glob('*.jpg'))[:2]]
        cls.rgb = torch.tensor(np.stack([letterbox(Image.open(p).convert('RGB')) for p in files]), device='cuda')
        RESULTS['inputs'] = [str(p.relative_to(ROOT)) for p in files]
        RESULTS['signature'] = cls.uve.signature()

    def test_01_equivalent_to_official_single_image(self):
        for dtype, atol in [(torch.float32, .001)]:
            with torch.no_grad(), torch.autocast('cuda', dtype=dtype, enabled=dtype != torch.float32):
                _, actual, grid = self.uve(self.rgb, return_taps=True)
                x = self.uve.normalize(self.rgb)
                refs = [self.uve.model.encoder.encode(f[None])[0] for f in x]
                RESULTS[f'upstream_errors_{dtype}'] = [
                    {'max_abs':(a.float()-torch.cat([r[i] for r in refs]).float()).abs().max().item(),
                     'relative_rms':((a.float()-torch.cat([r[i] for r in refs]).float()).square().mean().sqrt()/
                                     torch.cat([r[i] for r in refs]).float().square().mean().sqrt()).item()}
                    for i,a in enumerate(actual)]
                for i, a in enumerate(actual):
                    reference = torch.cat([r[i] for r in refs])
                    torch.testing.assert_close(a, reference, atol=atol, rtol=1e-4 if dtype == torch.float32 else .01)
                RESULTS[f'upstream_max_abs_{dtype}'] = max((a-torch.cat([r[i] for r in refs])).abs().max().item() for i,a in enumerate(actual))
        self.assertEqual(grid, (14, 14))
        with torch.no_grad():
            expected = self.uve(self.rgb)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                guarded = self.uve(self.rgb)
            torch.testing.assert_close(expected, guarded, atol=0, rtol=0)

    def test_02_batch_and_future_isolation(self):
        with torch.no_grad():
            before = self.uve(self.rgb)
            changed = self.rgb.clone(); changed[1:] = 255-changed[1:]
            after = self.uve(changed)
            torch.testing.assert_close(before[0], after[0], rtol=0, atol=0)
            torch.testing.assert_close(before.flip(0), self.uve(self.rgb.flip(0)), atol=2e-4, rtol=1e-4)
            _ = self.uve(self.rgb.flip(0))
            torch.testing.assert_close(before, self.uve(self.rgb), atol=0, rtol=0)

    def test_03_original_depth_reuses_taps(self):
        with torch.no_grad():
            _, taps, shape = self.uve(self.rgb[:1], return_taps=True)
            # Focal=224 is a numerical contract fixture, not a calibrated accuracy test.
            actual = self.uve.depth_from_taps(taps, shape, [224.], 224)
            reference = self.uve.model.infer(self.uve.normalize(self.rgb[:1])[0], f_px=224.)['depth']
            torch.testing.assert_close(actual[0,0], reference, atol=2e-4, rtol=2e-4)
            RESULTS['depth_scope'] = 'shared-decoder numerical equivalence only; not depth accuracy'

    def test_04_multicamera_prefix_and_missing_mask(self):
        model = MultiCameraDepthPro2UVE().cuda().eval()
        # Repeated real images exercise interface only, not six-camera accuracy.
        frames = self.rgb[:1].reshape(1,1,1,224,224,3).expand(1,4,6,-1,-1,-1).clone()
        valid = torch.ones(1,4,6,dtype=torch.bool,device='cuda'); valid[:,:,5] = False
        with torch.no_grad():
            a = model(frames, valid)
            frames[:,2:] = 255-frames[:,2:]
            b = model(frames, valid)
            torch.testing.assert_close(a[:,:2], b[:,:2], atol=1e-5, rtol=1e-5)
            frames[:,:,5] = 17
            c = model(frames, valid)
            torch.testing.assert_close(b, c, atol=0, rtol=0)
        self.assertEqual(a.shape, (1,4,16,96))
        del model

    def test_05_last_block_gradient(self):
        model = DepthPro2UVE(frozen=False).cuda()
        features = model(self.rgb[:1])
        features.float().square().mean().backward()
        grads = [p.grad for p in model.model.encoder.blocks[-1].parameters() if p.requires_grad]
        self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
        self.assertGreater(sum(g.abs().sum().item() for g in grads), 0)
        self.assertTrue(all(p.grad is None for p in model.model.encoder.blocks[0].parameters()))
        self.assertTrue(all(p.grad is None for p in self.uve.parameters()))
        RESULTS['partial_unfreeze'] = 'last-block graph verified; NOT a fine-tuned checkpoint'
        del model

    def test_06_benchmark(self):
        rgb = self.rgb[:1].expand(32,-1,-1,-1).contiguous()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for _ in range(3): self.uve(rgb)
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(10): self.uve(rgb)
            end.record(); torch.cuda.synchronize()
        RESULTS['benchmark'] = {'batch':32, 'image_hw':[224,224], 'precision':'fp32 UVE',
            'encoding_ms_per_image':start.elapsed_time(end)/320,
            'peak_allocated_GiB':torch.cuda.max_memory_allocated()/1024**3,
            'excludes':'JPEG, transfers, planning; existing training may contend for GPU',
            'device':torch.cuda.get_device_name(), 'torch':str(torch.__version__)}


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    RESULTS.update(passed=result.wasSuccessful(), tests=result.testsRun)
    save_json(OUTPUT/'uve-verification.json', RESULTS)
    raise SystemExit(0 if result.wasSuccessful() else 1)
