"""Geometry, causality, diffusion, and trainable-branch contracts for InternData."""
import ast
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.navdp_intern_data import robot_poses, relative_xyt, action_deltas, valid_starts, scene_split, InternWindows
from scripts.navdp_intern_model import NavDPIntern


class InternContracts(unittest.TestCase):
    def test_coordinate_roundtrip_and_left_turn(self):
        camera_basis = np.array([[0., 0., 1., 0.], [-1., 0., 0., 0.], [0., -1., 0., 0.], [0., 0., 0., 1.]])
        world = np.tile(np.eye(4), (3, 1, 1))
        world[1, :2, 3] = [.25, 0]
        world[2, :2, 3] = [.25, .25]
        world[2, :2, :2] = [[0, -1], [1, 0]]
        for pitch in (0, 15, 30, 45):
            rotation = np.eye(4)
            a = np.deg2rad(-pitch)
            rotation[1:3, 1:3] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
            recovered = robot_poses(world @ camera_basis @ rotation, pitch)
            np.testing.assert_allclose(recovered, world, atol=1e-7)
            actual = relative_xyt(recovered, 0, [1, 2])
            np.testing.assert_allclose(actual, [[.25, 0, 0], [.25, .25, np.pi/2]], atol=1e-6)

    def test_agrees_with_official_vlnce_pose_consumer(self):
        source = ROOT/'source/InternNav/internnav/dataset/internvla_n1_lerobot_dataset.py'
        node = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef)
                    and n.name == 'get_trajectory_relative_to_frame')
        scope = {'np': np}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), scope)
        rows = pq.read_table(ROOT/'runs/data-audit-20261201/intern-episode_000000.parquet').to_pydict()
        for camera in ('125cm_0deg', '125cm_30deg', '125cm_45deg', '60cm_15deg', '60cm_30deg'):
            pitch = int(camera.split('_')[1].removesuffix('deg'))
            original = np.array(rows[f'pose.{camera}'])
            actual = relative_xyt(robot_poses(original, pitch), 0, np.arange(len(original)))
            expected = scope['get_trajectory_relative_to_frame'](original, pitch)
            np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_step_normalization_and_yaw_wrap(self):
        target = np.array([[.25, 0, .2], [.5, .25, .3]], np.float32)
        delta = action_deltas(target)
        np.testing.assert_allclose(delta, [[1, 0, .2], [1, 1, .1]], atol=1e-6)
        restored = np.cumsum(delta, axis=0); restored[:, :2] /= 4
        np.testing.assert_allclose(restored, target, atol=1e-6)

    def test_missing_frames_and_time_gaps_rejected(self):
        poses = np.tile(np.eye(4), (60, 1, 1)); poses[:, 0, 3] = np.arange(60)*.1
        times = np.arange(60)/30; rgb = np.ones(60, bool); depth = rgb.copy()
        clean, _ = valid_starts(poses, times, rgb, depth)
        self.assertIn(20, clean)
        rgb[20] = False
        starts, rejected = valid_starts(poses, times, rgb, depth)
        self.assertNotIn(20, starts); self.assertNotIn(27, starts); self.assertIn(28, starts)
        self.assertGreater(rejected['missing_or_invalid_observation'], 0)
        times[30:] += .1
        starts, rejected = valid_starts(poses, times, np.ones(60, bool), depth)
        self.assertNotIn(20, starts)
        self.assertGreater(rejected['noncontiguous_recorded_steps'], 0)

    def test_scene_assignment_stable_and_disjoint(self):
        scenes = [f'scene_{i}' for i in range(49)]
        result = scene_split(scenes)
        self.assertEqual(result, scene_split(list(reversed(scenes))))
        self.assertEqual(sum(s == 'val' for s in result.values()), 10)

    def test_real_history_padding_and_no_future_inputs(self):
        data = InternWindows(ROOT/'runs/navdp-intern-full-20261202/data', 'train')
        row, start = data.items[0]
        sample = data[0]
        self.assertEqual(sample['rgb'].shape, (8, 64, 384))
        self.assertEqual(sample['target'].shape, (24, 3))
        self.assertTrue(torch.all(sample['rgb'][~sample['history_valid']] == 0))
        features, _ = data.cache[row]
        np.testing.assert_allclose(sample['rgb'][-1], features[start])
        self.assertEqual(set(sample), {'rgb', 'depth', 'history_valid', 'target', 'actions', 'cv', 'token', 'scene'})
        self.assertLessEqual(sample['depth'].max(), 5)

    def test_real_rgbd_gradients_and_scheduler(self):
        torch.set_num_threads(4)
        torch.manual_seed(17)
        data = InternWindows(ROOT/'runs/navdp-intern-full-20261202/data', 'train')
        sample = data[0]
        batch = {k: v[None].cuda() for k, v in sample.items() if torch.is_tensor(v)}
        model = NavDPIntern(decoder_layers=1).cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss, _ = model.training_loss(batch)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for module in (model.depth_encoder, model.fusion, model.project, model.decoder, model.noise_head, model.critic_head):
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            self.assertTrue(grads)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))
            self.assertGreater(sum(g.abs().sum().item() for g in grads), 0)
        model.eval()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            a, scores = model.sample(batch, torch.Generator(device='cuda').manual_seed(1))
            b, other = model.sample(batch, torch.Generator(device='cuda').manual_seed(1))
        self.assertEqual(a.shape, (1, 3, 24, 2))
        torch.testing.assert_close(a, b); torch.testing.assert_close(scores, other)
        self.assertTrue(torch.isfinite(a).all())


if __name__ == '__main__':
    unittest.main(verbosity=2)
