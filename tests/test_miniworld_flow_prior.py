from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from miniworld_flow_prior import estimate_backward_flow, extrapolate_flow, load_cv2, predict_flow_prior, remap_with_backward_flow


def example():
    rng = np.random.default_rng(17)
    image = rng.integers(0, 256, (96, 128, 3), dtype=np.uint8)
    history = np.stack([np.roll(image, i*2, axis=1) for i in range(4)])
    return {"history_rgb": history, "history_timestamp_s": np.array([9.7,9.8,9.9,10.]), "cutoff_timestamp_s": 10.}


class FlowPriorTests(unittest.TestCase):
    def test_zero_flow_is_exact_identity(self):
        image = example()["history_rgb"][-1]
        out = remap_with_backward_flow(image, np.zeros((*image.shape[:2],2), np.float32), displacement_multiplier=8.)
        np.testing.assert_array_equal(out["frames"], image)
        self.assertTrue(out["valid"].all())

    def test_negative_backward_horizontal_flow_moves_object_right(self):
        image = np.zeros((32,32,3),np.uint8); image[16,10] = 255
        flow = np.zeros((32,32,2),np.float32); flow[...,0] = -2.
        out = remap_with_backward_flow(image,flow,displacement_multiplier=1.)
        np.testing.assert_array_equal(out["frames"][16,12], [255,255,255])
        np.testing.assert_array_equal(out["frames"][16,10], [0,0,0])
        self.assertFalse(out["valid"][:, :2].any())

    def test_positive_backward_horizontal_flow_moves_object_left(self):
        image = np.zeros((32,32,3),np.uint8); image[16,10] = 255
        flow = np.zeros((32,32,2),np.float32); flow[...,0] = 2.
        out = remap_with_backward_flow(image,flow,displacement_multiplier=1.)
        np.testing.assert_array_equal(out["frames"][16,8], [255,255,255])

    def test_zero_gain_exact_repeat(self):
        sample = example()
        out = predict_flow_prior(sample, time_gain=0)
        np.testing.assert_array_equal(out["frames"], np.repeat(sample["history_rgb"][-1:],9,axis=0))
        self.assertTrue(out["valid"].all())

    def test_estimated_current_to_previous_sign_and_magnitude(self):
        flow = estimate_backward_flow(example())["backward_flow_px"]
        median = np.median(flow[20:-20,20:-20].reshape(-1,2),axis=0)
        self.assertAlmostEqual(float(median[0]),-2.,delta=.15)
        self.assertAlmostEqual(float(median[1]),0.,delta=.15)

    def test_future_fields_never_affect_estimate(self):
        sample = example(); changed = copy.deepcopy(sample)
        changed.update(rgb=np.zeros((9,96,128,3),np.uint8), timestamp_s=np.arange(9)*1000,
                       future_xy_m=np.full((8,2),np.nan), future_speed_mps=np.full(8,70))
        a,b = predict_flow_prior(sample),predict_flow_prior(changed)
        for key in ("frames","raw","valid"): np.testing.assert_array_equal(a[key],b[key])
        self.assertEqual(a["metadata"],b["metadata"])

    def test_only_final_two_history_images_estimate_motion(self):
        sample = example(); changed = copy.deepcopy(sample); changed["history_rgb"][:2] = 0
        a,b = estimate_backward_flow(sample),estimate_backward_flow(changed)
        np.testing.assert_array_equal(a["backward_flow_px"],b["backward_flow_px"])

    def test_actual_past_interval_sets_time_scale(self):
        image = np.zeros((32,32,3),np.uint8); image[16,10] = 255
        flow = np.zeros((32,32,2),np.float32); flow[...,0] = -2
        obs={"current_rgb":image,"backward_flow_px":flow,"history_interval_s":.2,"metadata":{}}
        out = extrapolate_flow(obs,future_frames=2,fps=10)
        np.testing.assert_array_equal(out["frames"][1,16,11],[255]*3)
        np.testing.assert_array_equal(out["frames"][2,16,12],[255]*3)

    def test_border_holes_marked_and_copy_current(self):
        image = example()["history_rgb"][-1]
        flow = np.full((*image.shape[:2],2),1000,np.float32)
        out = remap_with_backward_flow(image,flow,displacement_multiplier=1.)
        self.assertFalse(out["valid"].any())
        np.testing.assert_array_equal(out["frames"],image)

    def test_future_reverse_and_large_gap_history_rejected(self):
        for value in (10.01,9.8,10.3):
            sample=example(); sample["history_timestamp_s"][-1]=value
            with self.assertRaises(ValueError): estimate_backward_flow(sample)

    def test_invalid_flow_gain_and_history_rejected(self):
        image=example()["history_rgb"][-1]
        with self.assertRaises(ValueError): remap_with_backward_flow(image,np.full((96,128,2),np.nan),displacement_multiplier=1)
        with self.assertRaises(ValueError): predict_flow_prior(example(),time_gain=-1)
        sample=example(); sample["history_rgb"]=sample["history_rgb"][:3]
        with self.assertRaises(ValueError): estimate_backward_flow(sample)

    def test_fixed_nominal_query_times_and_seed(self):
        sample=example(); out=predict_flow_prior(sample)
        self.assertEqual(out["metadata"]["query_offsets_s"],[i/10 for i in range(9)])
        np.testing.assert_array_equal(out["frames"][0],sample["history_rgb"][-1])
        self.assertFalse(load_cv2().ocl.useOpenCL())


if __name__ == "__main__": unittest.main()
