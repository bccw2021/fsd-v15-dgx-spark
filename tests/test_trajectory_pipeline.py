"""Run from any directory with Python and PyTorch. All images and poses are synthetic."""
import contextlib
import gzip
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "scripts"))
import train_trajectory as runner


def write_rows(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def synthetic_index(root):
    """Two disjoint scenes each contain 12 poses; only the four input frames need images."""
    frames = []
    windows = []
    directions = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)
    for split in runner.SPLITS:
        tokens = []
        for step in range(12):
            token = f"{split}-{step}"
            tokens.append(token)
            # Heading north. Each half second the vehicle moves one meter north.
            pose = np.array([[0., -1., 0., 10.], [1., 0., 0., 20. + step],
                             [0., 0., 1., 0.], [0., 0., 0., 1.]])
            timestamp = step * 500_000 + 1_000_000
            cameras = {}
            for ci, camera in enumerate(runner.CAMERAS):
                path = f"samples/{camera}/{token}.jpg"
                if step < 4:
                    dest = root / path
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    Image.new("RGB", (64, 48), (20 * ci, 30 + step, 80)).save(dest)
                ext = np.eye(4)
                yaw = ci * math.pi / 3
                rot = np.array([[math.cos(yaw), -math.sin(yaw), 0.],
                                [math.sin(yaw), math.cos(yaw), 0.], [0., 0., 1.]])
                ext[:3, :3] = rot @ directions
                ext[2, 3] = 1.5
                cameras[camera] = {"path": path, "intrinsic": [[40,0,31.5], [0,40,23.5], [0,0,1]],
                                   "vehicle_from_camera": ext.tolist(),
                                   "timestamp_us": timestamp - 40000 + 5000 * ci}
            frames.append({"split": split, "token": token, "scene_token": split,
                           "frame_idx": step, "timestamp_us": timestamp, "speed_mps": 0. if step == 0 else 2.,
                           "global_from_vehicle": pose.tolist(), "cameras": cameras})
        windows.append({"split": split, "scene_token": split, "token": tokens[3],
                        "history": tokens[:4], "future": tokens[4:], "speed_mps": 2.,
                        "future_dt_s": [(i+1)*.5 for i in range(8)],
                        "future_xy_m": [[i+1.,0.] for i in range(8)]})
    write_rows(root / "frames.jsonl.gz", frames)
    write_rows(root / "windows.jsonl.gz", windows)
    return frames, windows


class TrajectoryPipelineTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.frames, self.windows = synthetic_index(self.root)

    def invoke(self, command, *args):
        stdout = io.StringIO()
        argv = ["train_trajectory.py", command, "--manifest-dir", str(self.root),
                "--image-root", str(self.root), *map(str, args)]
        if command != "inventory":
            argv.extend(["--device", os.environ.get("FSD_TEST_DEVICE", "cpu")])
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(stdout):
            runner.main()
        return [json.loads(line) for line in stdout.getvalue().splitlines() if line.startswith("{")]

    def test_geometry_and_coverage(self):
        idx = runner.WindowIndex(self.root, self.root)
        for split in runner.SPLITS:
            self.assertEqual(idx.coverage()[split]["complete"], 1)
            self.assertEqual(idx.coverage()[split]["complete_scenes"], 1)
        rgb, k, ext, warp, cond, target = runner.TrajectoryData(idx, "train", (32, 32))[0][:6]
        self.assertEqual(tuple(rgb.shape), (4, 6, 3, 32, 32))
        self.assertEqual(k[0, 0, 0, 2].item(), 15.5)
        self.assertEqual(k[0, 0, 1, 2].item(), 15.5)
        self.assertEqual(ext[0, 0, 2, 3].item(), 1.5)
        torch.testing.assert_close(warp[1], torch.tensor([[1.,0,1], [0,1,0], [0,0,1]]))
        self.assertTrue(torch.all(cond[:, 3] == 1))
        torch.testing.assert_close(target[-1], torch.tensor([8., 0.]))
        first_path = self.root / self.frames[0]["cameras"]["CAM_FRONT"]["path"]
        first_path.unlink()
        coverage = self.invoke("inventory")[0]["coverage"]
        self.assertEqual(coverage["train"]["complete"], 0)
        self.assertEqual(coverage["train"]["complete_scenes"], 0)
        self.assertEqual(coverage["train"]["indexed_scenes"], 1)
        self.assertEqual(coverage["val"]["complete"], 1)
        with self.assertRaisesRegex(ValueError, "No complete train"):
            self.invoke("train", "--checkpoint", self.root / "missing.pt")

    def test_train_resume_evaluate(self):
        checkpoint = self.root / "model.pt"
        opts = ["--checkpoint", checkpoint, "--image-size", 32, 32, "--grid-cell-m", 2]
        logs = self.invoke("train", *opts)
        self.assertEqual(logs[-1]["windows"], 1)
        first = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.assertEqual(first["epoch"], 1)
        epoch2 = self.invoke("train", *opts, "--resume")[-1]
        self.assertEqual(epoch2["epoch"], 2)
        second = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.assertEqual(second["training_runs"][-1]["resumed_from_epoch"], 1)
        self.assertEqual(second["training_runs"][-1]["window_tokens"], ["train-3"])
        self.assertEqual(second["training_status"]["display"], "untrained")
        self.assertFalse(torch.equal(first["model"]["planner.2.weight"], second["model"]["planner.2.weight"]))
        metrics = self.invoke("evaluate", "--checkpoint", checkpoint)[-1]
        self.assertEqual(metrics["windows"], 1)
        for key in ("top1_ADE_m", "top1_FDE_m"):
            self.assertTrue(math.isfinite(metrics[key]))
        self.assertLessEqual(metrics["oracle_minADE_m"], metrics["top1_ADE_m"] + 1e-6)
        self.assertLessEqual(metrics["oracle_minFDE_m"], metrics["top1_FDE_m"] + 1e-6)
        self.assertAlmostEqual(metrics["same_windows_CV_ADE_m"], 0., places=7)
        self.assertAlmostEqual(metrics["same_windows_CV_FDE_m"], 0., places=7)
        second["training_scenes"].append("val")
        torch.save(second, checkpoint)
        with self.assertRaisesRegex(ValueError, "scene was used for training"):
            self.invoke("evaluate", "--checkpoint", checkpoint)

    def test_exposure_is_causal_and_future_times_match(self):
        frame = self.frames[1]
        frame["cameras"]["CAM_FRONT_LEFT"]["timestamp_us"] = frame["timestamp_us"] + 1
        write_rows(self.root / "frames.jsonl.gz", self.frames)
        coverage = self.invoke("inventory")[0]["coverage"]
        self.assertEqual(coverage["train"]["image_complete"], 1)
        self.assertEqual(coverage["train"]["noncausal"], 1)
        self.assertEqual(coverage["train"]["complete"], 0)
        self.windows[0]["future_dt_s"][0] = 5.
        write_rows(self.root / "windows.jsonl.gz", self.windows)
        with self.assertRaisesRegex(ValueError, "Future time offsets"):
            self.invoke("inventory")

    def test_top1_uses_model_selection(self):
        target = torch.zeros((1, 8, 2))
        paths = target[:, None].repeat(1, 3, 1, 1)
        paths[:, 1, :, :] = torch.tensor([3., 4.])
        errors = runner.selected_errors(paths, torch.tensor([[0., 1., 0.]]), target)
        torch.testing.assert_close(errors, torch.full((1,8), 5.))

    def test_oracle_ade_and_fde_can_choose_different_paths(self):
        target = torch.zeros((1, 8, 2))
        paths = torch.zeros((1, 3, 8, 2))
        paths[0, 0, :, 0] = 1.  # Best mean error, terminal error 1 m.
        paths[0, 1, :7, 0] = 4.  # Best endpoint, poor mean error.
        paths[0, 2, :, 0] = 5.  # Model's preferred candidate.
        errors = runner.selected_errors(paths, torch.tensor([[0., 0., 1.]]), target)
        best, min_fde = runner.oracle_errors(paths, target)
        torch.testing.assert_close(errors, torch.full((1, 8), 5.))
        torch.testing.assert_close(best, torch.ones((1, 8)))
        torch.testing.assert_close(min_fde, torch.zeros(1))

    def test_large_time_gap_is_rejected(self):
        for frame in self.frames:
            if frame["split"] == "train" and frame["frame_idx"] >= 2:
                frame["timestamp_us"] += 300_000
        write_rows(self.root / "frames.jsonl.gz", self.frames)
        with self.assertRaisesRegex(ValueError, "time gap"):
            self.invoke("inventory")


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
