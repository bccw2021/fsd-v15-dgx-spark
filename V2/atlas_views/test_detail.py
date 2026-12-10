"""CPU regression for the long-view adapter and native P0 heads.

Run from the repository root: python3 -B -m unittest V2.atlas_views.test_detail
"""
import ast
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from V2.atlas_views.detail import _project, _read, _sources, _travel, detail_condition
from V2.atlas_views.geometry import path
from V2.atlas_views.inputs import default_K


def _head(file, name):
    # Isolate the archived definition from the parent script's GPU and data
    # initialization. No import-time writes and no modified archived classes.
    cls, = (c for c in ast.parse(file.read_text()).body
            if isinstance(c, ast.ClassDef) and c.name == name)
    env = dict(torch=torch, nn=nn, F=F, VARIANTS=["retrieval", "mean", "single", "shuffle", "off"])
    exec(compile(ast.Module([cls], []), str(file), "exec"), env)
    return env[name]


class LongDetail(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        runs = Path(__file__).resolve().parents[2]/"runs"
        cls.net = [
            _head(runs/"v2-pan-retrieval-20261209/reader.py", "LocalCrossAttention")(6912),
            _head(runs/"v2-pan-contrast-20261209/network.py", "Detail")(),
            _head(runs/"v2-pan-lamp-yaw-20261209/objectives.py", "PhaseReader")(),
        ]
        ckpt = runs/"v2-pan-lamp-yaw-20261209/training/joint/epoch-1.pt"
        if ckpt.is_file():
            record = json.loads((ckpt.parent/"result.json").read_text())
            with ckpt.open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == record["checkpoints"][ckpt.name]
            state = torch.load(ckpt, map_location="cpu", weights_only=True)
            assert state["step"] == 58
            for module, key in zip(cls.net, ["reader", "detail", "phase"]):
                module.load_state_dict(state[key], strict=True)
        for module in cls.net:
            module.eval().requires_grad_(False)
        cls.K = default_K()
        cls.Kt = torch.as_tensor(cls.K, dtype=torch.float32)
        rng = torch.Generator().manual_seed(259)
        cls.taps = [torch.randn(16, 384, 16, 28, generator=rng) for _ in range(2)]

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_native_eight_frame_parity(self):
        # Original query at s=1 uses negative yaw and t = (local_index+1)/8.
        reader, detail, phase = self.net
        rng = torch.Generator().manual_seed(19)
        ids = torch.full((8*448, 100), -1)
        ids[1::47, :25] = torch.arange(25)
        gate = (ids[:, 12] >= 0).float()
        h = dict(ids=ids[None], gate=gate[None], edge=torch.arange(8*448)%448,
                 bank=torch.randn(448, 768, generator=rng),
                 cutoff=torch.randn(448, 768, generator=rng),
                 hp=torch.randn(448, 384, generator=rng),
                 mass=torch.full((8*448, 4), .25), age=torch.tensor([.2]))
        h0 = dict(h, edge=h["edge"][None], mass=h["mass"][None])
        pooled, w, pos = reader(h0, 1, "retrieval")
        correction, _ = detail(h0, 1, "contrast", w, pos)
        reference = pooled+correction+phase(reader, detail, h0, 1, w, pos)
        actual = _read(*self.net, h, torch.arange(1, 9).float()/8, -torch.ones(8))
        torch.testing.assert_close(actual, reference, atol=0., rtol=0.)

    def test_depth_buffer_and_single_view(self):
        # A near surface present in two historical frames hides a farther cutoff.
        depths = torch.tensor([10., 10., 80.])[:, None, None].expand(-1, 64, 112)
        xyz, valid, mask = _sources(depths, self.Kt, np.zeros(3))
        ids, mass, conf, _, counts = _project(xyz, valid, mask, torch.eye(4)[None], self.Kt)
        self.assertEqual(counts.tolist(), [[0, 7168, 7168]])
        self.assertTrue((conf == 1).all())
        self.assertTrue((ids[:, 12] == 448+torch.arange(448)).all())
        self.assertTrue((ids[:, 37] == torch.arange(448)).all())
        self.assertTrue((ids[:, 50:] == -1).all())
        self.assertTrue((mass[:, :2] == .5).all())
        self.assertEqual(ids[0, 11].item(), -1)  # cannot wrap to the last column
        xyz, valid, mask = _sources(depths[-1:], self.Kt, np.zeros(1))
        p = torch.from_numpy(path("pan_right", 61)[[0, -1]]).float()
        ids, _, conf, _, counts = _project(xyz, valid, mask, p, self.Kt)
        self.assertEqual(counts[0].tolist(), [7168, 0, 7168])
        self.assertTrue(0 < counts[1, 2] < 7168)
        self.assertTrue((ids[conf == 0] == -1).all())
        self.assertTrue((ids[:, 25:] == -1).all())
        self.assertTrue((conf.reshape(2, 16, 28)[1, :, -1] == 0).all())

    def test_all_times_and_coverage(self):
        # A compact observed plane makes the CPU test quick. Invalid depth must
        # never be filled or replaced by a corresponding generated frame.
        for n, trajectory, frames in [(1, "pan_right", 61), (16, "orbit_left", 121)]:
            depths = torch.full((n, 64, 112), torch.nan)
            depths[:, 29:35, 51:61] = 100.
            if trajectory == "pan_right":
                # The centre patch leaves the 38-degree field by the last frame.
                depths[:, 29:35, 95:106] = 100.
            trace = []
            hook = self.net[0].query.register_forward_pre_hook(
                lambda _, args: trace.extend(args[0][:, -3].unique().tolist()))
            try:
                feat, report = detail_condition(*self.net, *(x[:n] for x in self.taps),
                    depths, np.arange(n)/10, path(trajectory, frames), self.K,
                    speeds=np.full(n, 4.) if n == 16 else None)
            finally:
                hook.remove()
            self.assertEqual(tuple(feat.shape), (1, 1+(frames-1)//4, 64, 16, 28))
            self.assertFalse(feat[:, 0].any())
            self.assertTrue(torch.isfinite(feat).all())
            self.assertTrue(feat[:, -1].abs().sum() > 0)
            self.assertEqual(len(report["support"]), frames-1)
            self.assertEqual(report["source_frames"], n)
            self.assertTrue(0 < report["coverage"] < 1)
            np.testing.assert_allclose(trace, np.arange(1, frames)/(frames-1), atol=1e-6)
            json.dumps(report, allow_nan=False)

    def test_no_evidence_and_invalid_history(self):
        f = [t[:1] for t in self.taps]
        dep = torch.zeros(1, 64, 112)
        y, stats = detail_condition(*self.net, *f, dep, [0.], path("pan_left", 61), self.K)
        self.assertFalse(y.any())
        self.assertEqual(stats["coverage"], 0.)
        age, travel = _travel(np.array([0., .5, 1.]), [0., 2., 4.])
        np.testing.assert_allclose(age, [1., .5, 0.])
        np.testing.assert_allclose(travel, [2., 1.5, 0.])
        with self.assertRaises(ValueError):
            detail_condition(*self.net, *self.taps, dep.expand(16, -1, -1),
                             np.zeros(16), path("pan_left", 61), self.K)
        with self.assertRaises(ValueError):
            detail_condition(*self.net, *f, dep, [0.], path("pan_left", 61), self.K,
                             speeds=[np.nan])


if __name__ == "__main__":
    unittest.main()
