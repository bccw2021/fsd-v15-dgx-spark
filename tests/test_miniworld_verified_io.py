"""CPU-only admission, lossless arrival and actual encoder-call evidence tests."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import miniworld_verified_io as vio
from run_miniworld_verified_online import select_histories


def observation(frame=2, epoch=0, clip="day", route="route-a", rgb=None):
    if rgb is None:
        rgb = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    return {"clip": clip, "route": route, "epoch": epoch, "frame_index": frame,
            "timestamp_s": 1000.+frame*.05, "source_elapsed_s": frame*.05,
            "speed_timestamp_s": 1000.+frame*.05-.02,
            "captured_at_unix": 10000.+frame*.05+.02,
            "source_due_at_unix": 10000.+frame*.05,
            "captured_monotonic": 20.+frame*.05+.02,
            "source_due_monotonic": 20.+frame*.05,
            "pause_total_seconds": 0., "input_preprocess_seconds": .001,
            "clock_lateness_seconds": .02, "rgb": rgb}


class FakeEncoder:
    """Tiny real Tensor operations, no weights or device initialization."""
    def __init__(self):
        self.calls = []
        self.last_output = None

    def encode(self, x, cache=None):
        self.calls.append((x, cache))
        # Cache presence produces a genuinely distinct deterministic result.
        tokens = x.mean(1).flatten(1)[..., None].repeat(1, 1, 4)
        tokens = tokens + (2. if cache is not None else 0.)
        self.last_output = ([tokens-3, tokens-2, tokens-1, tokens], (2, 3))
        return self.last_output


class FakeDriver:
    def __init__(self):
        self.batch = None
        self.returned = (torch.ones(1, 3, 8, 2), torch.tensor([[0., 1., 0.]]))

    def sample(self, batch, generator=None, candidates=3):
        self.batch = batch
        return self.returned


class VerifiedIOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_admission_first_per_epoch_slot_and_exact_replay_anchor_exclusion(self):
        a = vio.Admission()
        self.assertEqual(a.choose("day", "route-a", 0, 32, 1.6), (True, "admitted"))
        self.assertEqual(a.choose("day", "route-a", 0, 40, 2.), (False, "not_first_prediction_in_4s_slot"))
        self.assertEqual(a.choose("day", "route-a", 0, 82, 4.1), (True, "admitted"))
        self.assertEqual(a.choose("day", "route-a", 1, 32, 1.6), (False, "repeated_route_anchor"))
        # A rejected duplicate remains the first published prediction in this
        # new epoch slot; a later anchor in that same slot is not substituted.
        self.assertEqual(a.choose("day", "route-a", 1, 40, 2.), (False, "not_first_prediction_in_4s_slot"))
        self.assertEqual(a.choose("night", "route-b", 2, 32, 1.6), (True, "admitted"))
        self.assertEqual(a.count, 3)
        self.assertEqual(a.windows, {("route-a", 32), ("route-a", 82), ("route-b", 32)})

    def test_admission_fixed_cap_never_counts_rejections(self):
        a = vio.Admission()
        limit = vio.POLICY["max_unique_windows"]
        self.assertEqual(limit, 256)
        for i in range(limit):
            self.assertTrue(a.choose("day", "route-a", 0, i*80, i*4.)[0])
        self.assertEqual(a.choose("day", "route-a", 0, 999999, 99999.),
                         (False, "predeclared_256_window_limit"))
        self.assertEqual(a.count, limit)
        self.assertEqual(len(a.windows), limit)
        self.assertNotIn(("route-a", 999999), a.windows)
        self.assertFalse(a.choose("day", "route-a", 1, 0, 0.)[0])
        self.assertEqual(a.count, limit)

    def test_lossless_rgb_distinct_epoch_arrivals_and_close(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            recorder = vio.ObservationRecorder(run)
            metadata = {"clip": "day", "route": "route-a", "source_directory": "/not-opened"}
            recorder.begin(0, metadata)
            first = observation(); original = first["rgb"].copy()
            recorder.record(first)
            arrival0 = json.loads((run/'arrivals/e00000/000002.json').read_text())
            pixels_file = run/arrival0["rgb_file"]
            np.testing.assert_array_equal(np.load(pixels_file, allow_pickle=False), original)
            self.assertEqual(np.load(pixels_file, allow_pickle=False).dtype, np.uint8)
            self.assertEqual(arrival0["rgb_sha256"], hashlib.sha256(pixels_file.read_bytes()).hexdigest())
            self.assertEqual(arrival0["epoch"], 0)
            self.assertNotIn("rgb", arrival0)
            recorder.record(observation(frame=4))
            recorder.close(0, "restart")
            closed = json.loads((run/'epochs/e00000.json').read_text())
            self.assertEqual(closed["state"], "closed")
            self.assertEqual(closed["reached_frame_index"], 4)
            recorder.begin(1, metadata)
            repeated = observation(epoch=1)
            repeated["captured_at_unix"] += 60
            recorder.record(repeated)
            arrival1 = json.loads((run/'arrivals/e00001/000002.json').read_text())
            self.assertEqual(arrival1["rgb_sha256"], arrival0["rgb_sha256"])
            self.assertEqual(arrival1["rgb_file"], arrival0["rgb_file"])
            self.assertNotEqual(arrival1["captured_at_unix"], arrival0["captured_at_unix"])
            self.assertEqual(json.loads((run/'arrivals/e00000/000002.json').read_text()), arrival0)
            np.testing.assert_array_equal(first["rgb"], original)

    def test_changed_replayed_rgb_rejected_in_same_instance_and_after_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = vio.ObservationRecorder(directory)
            meta = {"clip": "day", "route": "route-a"}
            recorder.begin(0, meta); recorder.record(observation()); recorder.close(0, "restart")
            recorder.begin(1, meta)
            changed = observation(epoch=1)
            changed["rgb"] = changed["rgb"].copy(); changed["rgb"][0, 0, 0] ^= 255
            with self.assertRaisesRegex(ValueError, "decoded differently"):
                recorder.record(changed)
            self.assertFalse((Path(directory)/'arrivals/e00001/000002.json').exists())
            second = vio.ObservationRecorder(directory)
            second.begin(2, meta)
            with self.assertRaisesRegex(ValueError, "decoded differently"):
                second.record(changed | {"epoch": 2})

    def test_epoch_identity_and_monotonicity_cannot_overwrite_arrival_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = vio.ObservationRecorder(directory)
            meta = {"clip": "day", "route": "route-a"}
            recorder.begin(0, meta); recorder.record(observation(frame=4))
            arrival_path = Path(directory)/'arrivals/e00000/000004.json'
            saved = arrival_path.read_bytes()
            for invalid in (observation(frame=4), observation(frame=2),
                            observation(frame=6, route="different-route"),
                            observation(frame=6, clip="night")):
                with self.subTest(frame=invalid["frame_index"], route=invalid["route"], clip=invalid["clip"]):
                    with self.assertRaises(ValueError): recorder.record(invalid)
            self.assertEqual(arrival_path.read_bytes(), saved)
            with self.assertRaises(ValueError): recorder.begin(0, meta)
            recorder.close(0, "done")
            with self.assertRaises(ValueError): recorder.record(observation(frame=6))

    def test_actual_encoder_trace_cache_frame_ids_hashes_and_real_driver_batch(self):
        encoder, driver = FakeEncoder(), FakeDriver()
        trace = vio.EncoderTrace(encoder); trace.install(); trace.attach_driver(driver)
        before_rng = torch.get_rng_state().clone()
        x = torch.arange(18, dtype=torch.float32).reshape(1, 3, 2, 3)
        trace.begin(); trace.phase("video", [34, 36, 38, 40])
        cache = object()
        for i in range(4):
            out = encoder.encode(x+i, cache) if i % 2 == 0 else encoder.encode(x+i, cache=cache)
            self.assertIs(out, encoder.last_output)
            self.assertEqual(trace.rows[-1]["last_tap_sha256"], vio.array_digest(out[0][-1].numpy()))
        trace.phase("driver", [10, 20, 30, 40])
        for i in range(4):
            out = encoder.encode(x+i)
            self.assertIs(out, encoder.last_output)
        batch = {"rgb": torch.arange(4*8*384, dtype=torch.float32).reshape(1, 4, 8, 384)}
        returned = driver.sample(batch, candidates=3)
        self.assertIs(returned, driver.returned)
        self.assertIs(driver.batch, batch)
        condition = torch.arange(24, dtype=torch.float32).reshape(1, 3, 2, 2, 2)
        result = trace.result(condition, {})
        self.assertEqual(len(encoder.calls), 8)
        self.assertEqual([r["call_id"] for r in result["calls"]], list(range(1, 9)))
        self.assertEqual([r["frame_index"] for r in result["calls"]], [34, 36, 38, 40, 10, 20, 30, 40])
        self.assertEqual([r["kv_cache_used"] for r in result["calls"]], [True]*4+[False]*4)
        self.assertEqual({r["encoder_object_id"] for r in result["calls"]}, {id(encoder)})
        self.assertEqual(result["driver_input"]["producer_call_ids"], [5, 6, 7, 8])
        self.assertEqual(result["driver_input"]["sha256"], vio.array_digest(batch["rgb"].numpy()))
        self.assertEqual(result["video_condition_sha256"], vio.array_digest(condition.numpy()))
        self.assertEqual(result["driver_feature_shape"], [1, 4, 8, 384])
        self.assertTrue(result["shared_encoder_object"]); self.assertFalse(result["shared_features"])
        self.assertFalse(result["joint_training"]); self.assertFalse(result["planned_trajectory_controls_video"])
        self.assertGreaterEqual(result["trace_seconds"], 0.)
        self.assertTrue(torch.equal(before_rng, torch.get_rng_state()))
        trace.begin()
        # A new window cannot borrow the preceding window's consumer hash.
        with self.assertRaises((ValueError, RuntimeError, AttributeError, TypeError)):
            trace.result(condition, {})
        trace.phase("driver", [42]); encoder.encode(x)
        driver.sample(batch)
        next_result = trace.result(condition, {})
        self.assertEqual(next_result["driver_input"]["producer_call_ids"], [9])
        self.assertEqual(len(next_result["calls"]), 1)

    def test_worker_selects_native_observed_histories_without_labels_or_cross_epoch(self):
        observations = [observation(frame=i) for i in range(0, 42, 2)]
        for row in observations:
            row["future_labels"] = object()  # Not a legitimate inference input.
        video, driver = select_histories(observations)
        self.assertEqual([r["frame_index"] for r in video], [34, 36, 38, 40])
        self.assertEqual([r["frame_index"] for r in driver], [10, 20, 30, 40])
        changed = deepcopy(observations); changed[-4]["epoch"] = 1
        self.assertIsNone(select_histories(changed))
        self.assertIsNone(select_histories([r for r in observations if r["frame_index"] != 20]))
        future_can = deepcopy(observations); future_can[-1]["speed_timestamp_s"] += 1.
        with self.assertRaises(ValueError): select_histories(future_can)


if __name__ == "__main__": unittest.main()
