"""Synthetic CPU contract checks; these are not driving model validation."""
import copy
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from miniworld_shared_uve_contract import shared_uve_window, ContractViolation
from miniworld_shared_driver_dataset import (NOMINAL_DT_S, XY_FRAME, TIMESTAMP_NOTE,
    driver_example, supervision_from_manifest, training_targets)
from test_miniworld_shared_uve_contract import fixture, AllowlistOnly


def example():
    features, kwargs = fixture()
    window = shared_uve_window(features, **kwargs)
    dt = torch.tensor(NOMINAL_DT_S, dtype=torch.float64)+.001
    cv = torch.stack((4*dt, torch.zeros_like(dt)), dim=1)
    row = {"sample_id": "window-1", "route": "scene-A", "eval_partition": "train",
        "split": "train", "recording_day": "2018-08-01", "sha256": "a"*64,
        "cutoff_timestamp_s": window.cutoff_timestamp_s,
        "history_timestamp_s": window.history_timestamp_s.tolist(),
        "history_speed_timestamp_s": window.history_speed_timestamp_s.tolist(),
        "history_speed_mps": window.history_speed_mps.tolist(),
        "cutoff_frame_index": 40, "history_raw_frame_indices": [34,36,38,40],
        "trajectory_label_raw_frame_indices": list(range(50,121,10)),
        "future_xy_m": (cv+torch.tensor([.2,.1])).tolist(), "future_dt_s": dt.tolist(),
        "can_cv_xy_m": cv.tolist(), "label_support_end_timestamp_s": window.cutoff_timestamp_s+float(dt[-1])}
    contract = {"trajectory_label_horizon_s": list(NOMINAL_DT_S), "xy_frame": XY_FRAME,
        "not_vehicle_center": True, "timestamp_note": TIMESTAMP_NOTE, "navigation": "unknown"}
    return window, row, contract


class SharedDriverDatasetTests(unittest.TestCase):
    def test_labels_separate_and_nominal_base_distinct_from_actual_cv(self):
        w, r, c = example(); obs, labels = driver_example(w, supervision_row=r, manifest_contract=c)
        self.assertEqual(tuple(obs['rgb'].shape), (4,8,384))
        self.assertFalse({'target','actions','base','future_dt_s','future_xy_m','can_cv_xy_m'} & obs.keys())
        self.assertEqual(obs['navigation'], 'unknown')
        self.assertEqual(labels.future_dt_s.dtype, torch.float64)
        t = training_targets(w, labels)
        nominal = torch.tensor(NOMINAL_DT_S)
        self.assertTrue(torch.equal(t['base'][:,0], 4*nominal))
        self.assertFalse(torch.equal(t['base'], t['cv']))
        torch.testing.assert_close(t['actions'].cumsum(0)/.04+t['base'], t['target'])
        self.assertAlmostEqual(labels.metadata()['max_abs_horizon_deviation_s'], .001)
        self.assertEqual(labels.metadata()['timestamp_note'], TIMESTAMP_NOTE)
        self.assertTrue(labels.metadata()['not_vehicle_center'])

    def test_future_target_changes_do_not_change_observations_and_are_detached(self):
        w, r, c = example(); original = w.driver_observations(); before = torch.get_rng_state().clone()
        r['future_xy_m'] = torch.tensor(r['future_xy_m'], requires_grad=True)
        a, la = driver_example(w, supervision_row=r, manifest_contract=c)
        changed = copy.copy(r); changed['future_xy_m'] = r['future_xy_m']+3
        b, lb = driver_example(w, supervision_row=changed, manifest_contract=c)
        for k in original:
            if isinstance(a[k], torch.Tensor): self.assertTrue(torch.equal(a[k], b[k]))
            else: self.assertEqual(a[k], b[k])
        self.assertFalse(la.future_xy_m.requires_grad); self.assertFalse(lb.future_xy_m.requires_grad)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_missing_sidecar_label_frames_and_history_frames_rejected(self):
        for key in ('future_xy_m','future_dt_s','can_cv_xy_m','trajectory_label_raw_frame_indices'):
            w,r,c=example();del r[key]
            with self.subTest(key=key), self.assertRaises(ContractViolation) as ctx:
                supervision_from_manifest(w,r,manifest_contract=c)
            self.assertEqual(ctx.exception.reason,'missing_sidecar')
        for key in ('trajectory_label_raw_frame_indices','history_raw_frame_indices','future_xy_m'):
            w,r,c=example();r[key]=r[key][:-1]
            with self.subTest(key=key), self.assertRaises(ContractViolation):
                supervision_from_manifest(w,r,manifest_contract=c)
        w,r,c=example()
        with self.assertRaises(ContractViolation):supervision_from_manifest(w,None,manifest_contract=c)

    def test_cross_route_sample_cutoff_and_test_partition_rejected(self):
        for key,value in (('route','scene-B'),('sample_id','other'),('cutoff_timestamp_s',1001.),('eval_partition','test')):
            w,r,c=example();r[key]=value
            with self.subTest(key=key), self.assertRaises(ContractViolation):
                supervision_from_manifest(w,r,manifest_contract=c)

    def test_future_can_is_rejected_before_feature_sharing_and_sidecar_must_match(self):
        f,kw=fixture();kw['history_speed_timestamp_s'][-1]=kw['cutoff_timestamp_s']+.01
        with self.assertRaises(ContractViolation) as ctx:shared_uve_window(f,**kw)
        self.assertEqual(ctx.exception.reason,'future_can')
        w,r,c=example();r['history_speed_timestamp_s'][-1]+=1
        with self.assertRaises(ContractViolation) as ctx:supervision_from_manifest(w,r,manifest_contract=c)
        self.assertEqual(ctx.exception.reason,'sidecar_observations')

    def test_original_timing_tolerance_and_cv_policy_are_explicit(self):
        for kind in ('horizon','order','cv','support','nonfinite'):
            w,r,c=example()
            if kind=='horizon':r['future_dt_s'][-1]=4.051
            elif kind=='order':r['future_dt_s'][2]=r['future_dt_s'][1]
            elif kind=='cv':r['can_cv_xy_m'][0][0]=999.
            elif kind=='support':r['label_support_end_timestamp_s']+=.1
            else:r['future_xy_m'][0][0]=float('nan')
            with self.subTest(kind=kind), self.assertRaises(ContractViolation):
                supervision_from_manifest(w,r,manifest_contract=c)

    def test_no_vehicle_frame_or_exposure_metadata_claim_is_accepted(self):
        for key,value in (('xy_frame','vehicle center'),('timestamp_note','shutter exposures'),
                          ('not_vehicle_center',False),('trajectory_label_horizon_s',[.1]*8)):
            w,r,c=example();c[key]=value
            with self.subTest(key=key), self.assertRaises(ContractViolation) as ctx:
                supervision_from_manifest(w,r,manifest_contract=c)
            self.assertEqual(ctx.exception.reason,'dataset_contract')

    def test_action_building_train_only_and_range_rejects_without_clipping(self):
        w,r,c=example();r.update(eval_partition='dev',split='val')
        labels=supervision_from_manifest(w,r,manifest_contract=c)
        with self.assertRaises(ContractViolation) as ctx:training_targets(w,labels)
        self.assertEqual(ctx.exception.reason,'training_partition')
        w,r,c=example();r['future_xy_m'][0][0]=1000
        labels=supervision_from_manifest(w,r,manifest_contract=c)
        with self.assertRaises(ContractViolation) as ctx:training_targets(w,labels)
        self.assertEqual(ctx.exception.reason,'action_range')

    def test_sidecar_reads_only_explicit_manifest_fields_no_cache_future_image(self):
        w,r,c=example(); guarded=AllowlistOnly(r)
        labels=supervision_from_manifest(w,guarded,manifest_contract=c)
        self.assertEqual(set(guarded.accessed),set(r))
        self.assertFalse({'rgb','target_latents','initial_latent','depth_m'} & set(guarded.accessed))
        self.assertEqual(tuple(labels.future_xy_m.shape),(8,2));self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':
    torch.set_num_threads(2);unittest.main(verbosity=2)
