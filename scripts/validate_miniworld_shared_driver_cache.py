"""Four fixed train/dev CPU examples; shared feature/driver label contract only.

The trusted existing loader deserializes full caches and checks raw NPZ RGB,
including future labels. A strict observation allowlist is imposed *after*
that loading boundary. Thus this proves consumer isolation, not a labels-free
storage loader. No image/encoder/planner/video-model execution is performed.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform

import torch
from torch.nn import functional as F

from miniworld_runtime import ROOT, setup, sha256
from prepare_miniworld_optimize_cache import inventory, load_sample, atomic_json
from miniworld_shared_uve_contract import from_cached_observations
from miniworld_shared_driver_dataset import driver_example, training_targets
from miniworld_motion_condition import condition_for_motion, causal_current_speed

MANIFEST_SHA = "dfcdbd68edc51d649229fb9884553ea9a760f78e8dfd4070767dbad3eaa5bff9"
CACHE_SHA = "bdaebebd8f98355fb4d5446c9a19f30f5f1f66cbf09a0742447b6d2b60a3dc4f"
SHARED_SHA = "6ebb868c0e280fd7f7024865ff7da7a93740e30dece0c978487d17eadb2043a5"
SHARED_KEYS = ("uve_features", "uve_reset_reasons", "history_timestamp_s",
    "history_speed_timestamp_s", "history_speed_mps", "cutoff_timestamp_s", "route", "sample_id")
CONDITION_KEYS = ("uve_features", "history_timestamp_s", "history_speed_timestamp_s",
    "history_speed_mps", "cutoff_timestamp_s", "intrinsic", "initial_latent")
SOURCES = ("scripts/validate_miniworld_shared_driver_cache.py",
    "scripts/miniworld_shared_driver_dataset.py", "scripts/miniworld_shared_uve_contract.py",
    "scripts/prepare_miniworld_optimize_cache.py", "scripts/miniworld_motion_condition.py",
    "scripts/miniworld_experiment_condition.py", "scripts/miniworld_conditioned.py",
    "scripts/miniworld_runtime.py", "scripts/prepare_miniworld_single.py",
    "scripts/navdp_depthpro2_road.py", "source/MiniWorld/miniworld/conditioning/actions.py",
    "source/MiniWorld/miniworld/conditioning/poses.py")


class OnlyObservations(Mapping):
    def __init__(self, values):
        self._values = values
        self.accessed = []

    def __getitem__(self, key):
        self.accessed.append(key)
        if key not in self._values:
            raise AssertionError("Forbidden model-input lookup: " + key)
        return self._values[key]

    def __iter__(self):
        raise AssertionError("No enumeration of a mixed-label container")

    def __len__(self):
        raise AssertionError("No mixed-label container length lookup")


def tensor_sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU-only validation requires CUDA uninitialized")
    setup(); torch.set_num_threads(2)
    if sha256(ROOT/"scripts/miniworld_shared_uve_contract.py") != SHARED_SHA:
        raise ValueError("Reviewed shared UVE contract changed")
    inv = inventory(args.data_run, partitions={"train", "dev"})
    if (inv['manifest_sha256'], inv['cache_index_sha256']) != (MANIFEST_SHA, CACHE_SHA):
        raise ValueError("Expected frozen optimize manifest/cache")
    manifest = json.loads((args.data_run/"data/manifest.json").read_text())
    ids = {part: sorted(sid for sid,row in inv['data_rows'].items() if row['eval_partition']==part)[:2]
           for part in ('train','dev')}
    if any(len(values)!=2 for values in ids.values()):
        raise ValueError("Expected two fixed lexicographic first samples in each partition")
    args.out.mkdir(parents=True, exist_ok=False)
    plan = {"schema":"miniworld-shared-driver-cache-validation-plan-v1",
        "created_utc":datetime.now(timezone.utc).isoformat(), "data_run":str(args.data_run),
        "selection":"First two lexicographically sorted sample IDs per train/dev, fixed before payload loading",
        "sample_ids":ids, "manifest_sha256":inv['manifest_sha256'],
        "cache_index_sha256":inv['cache_index_sha256'],
        "source_sha256":{path:sha256(ROOT/path) for path in SOURCES},
        "environment":{"torch":str(torch.__version__),"python":platform.python_version(),
                       "device":"cpu","cuda_initialized":False,"threads":2},
        "scope":"Consumer data/tensor contracts only; no driving/video prediction or training",
        "sealed_test_payloads_read":False,
        "loader_limitation":"Trusted load_sample loads complete cache labels and checks future raw RGB. Only consumer access after this boundary is label-isolated."}
    atomic_json(args.out/"plan.json", plan)
    rows = []
    for part in ('train','dev'):
        for sid in ids[part]:
            sample = load_sample(args.data_run, inv, sid)
            guarded = OnlyObservations({k:sample[k] for k in SHARED_KEYS})
            window = from_cached_observations(guarded, encoder_signature=inv['uve_signature'],
                                             camera_id='comma2k19-front-EON')
            observed = OnlyObservations({k:sample[k] for k in CONDITION_KEYS})
            condition, motion = condition_for_motion(observed, rollout_frames=3, units_per_meter=.01, device='cpu')
            features, valid = window.video_features(3)
            assert torch.equal(features, condition[:,:,720:1104])
            assert torch.equal(valid, condition[:,:,1104:1105])
            assert window.history_features.data_ptr() == sample['uve_features'].data_ptr()
            assert window.video_last_features.data_ptr() == sample['uve_features'][-1].data_ptr()
            expected_pool = F.adaptive_avg_pool2d(sample['uve_features'], (2,4)).flatten(2).transpose(1,2)
            assert torch.equal(window.driver_rgb_tokens, expected_pool)
            driver, sidecar = driver_example(window, supervision_row=inv['data_rows'][sid], manifest_contract=manifest['contract'])
            assert tuple(driver['rgb'].shape) == (4,8,384)
            assert torch.equal(driver['history_dt'], (sample['history_timestamp_s']-sample['history_timestamp_s'][-1]).float())
            assert torch.equal(driver['speed'], sample['history_speed_mps'].float())
            assert window.latest_can.speed_mps == motion['speed_mps']
            assert window.latest_can.timestamp_s == motion['speed_timestamp_s']
            assert window.latest_can.age_s == motion['speed_age_s']
            assert set(guarded.accessed)==set(SHARED_KEYS)
            assert set(observed.accessed)==set(CONDITION_KEYS)
            assert not {'future_xy_m','future_dt_s','can_cv_xy_m','actions','base','target','target_latents'} & set(driver)
            record = {"sample_id":sid,"partition":part,"route":sample['route'],
                "source_sha256":inv['data_rows'][sid]['sha256'],"cache_sample_sha256":inv['cache_rows'][sid]['sha256'],
                "shared_metadata":window.metadata(),"supervision_metadata":sidecar.metadata(),
                "consumer_reads":{"shared":sorted(set(guarded.accessed)),"condition":sorted(set(observed.accessed)),
                                  "driver_observation_keys":sorted(driver)},
                "video_condition_uve_bitexact":True,"video_condition_validity_bitexact":True,
                "shared_feature_storage_reused":True,"road_pool_shape":[4,8,384],"road_pool_bitexact":True,
                "actual_history_dt_exact":True,"causal_speed_exact_to_current_condition_builder":True,
                "sha256":{"latest_observed_uve":tensor_sha(window.video_last_features),
                    "driver_pooled_tokens":tensor_sha(driver['rgb']),"trajectory_labels":tensor_sha(sidecar.future_xy_m)},
                "training_target_transform":None}
            if part=='train':
                targets = training_targets(window, sidecar)
                torch.testing.assert_close(targets['actions'].cumsum(0)/.04+targets['base'],targets['target'])
                record['training_target_transform']={"nominal_dt_s":targets['nominal_dt_s'].tolist(),
                    "base_vs_actual_cv_max_abs_m":float((targets['base']-targets['cv']).abs().max()),
                    "max_abs_action":float(targets['actions'].abs().max()),
                    "unclipped":True,"optimizer_steps":0,"model_forwards":0}
            rows.append(record)
    assert not torch.cuda.is_initialized()
    assert sha256(args.data_run/'data/manifest.json') == inv['manifest_sha256']
    assert sha256(args.data_run/'cache/index.json') == inv['cache_index_sha256']
    assert all(sha256(ROOT/path)==digest for path,digest in plan['source_sha256'].items())
    result = {"schema":"miniworld-shared-driver-cache-validation-v1","status":"passed",
        "plan_sha256":sha256(args.out/'plan.json'),"samples":rows,"counts":{"train":2,"dev":2},
        "routes":len({r['route'] for r in rows}),"recording_days":len({r['supervision_metadata']['recording_day'] for r in rows}),
        "max_abs_label_timing_deviation_s":max(r['supervision_metadata']['max_abs_horizon_deviation_s'] for r in rows),
        "cuda_initialized":False,"encoder_invocations":0,"model_forwards":0,"optimizer_steps":0,
        "test_payloads_read":False,"frozen_sources_unchanged":True,
        "limits":[plan['loader_limitation'],"Two windows per partition, only two routes; no quality/generalization claim",
            manifest['contract']['timestamp_note'],manifest['contract']['xy_frame']+'; not vehicle center; no calibrated extrinsics',
            "Offline hash-verified cache contract only; no live encoder reset integration execution",
            "CPU UVE channels are bitexact; no claim of full CPU/CUDA pose-encoding equivalence",
            "Old RoadNavDP weights have not been loaded, adapted, trained or evaluated with these features"]}
    atomic_json(args.out/'results.json', result)
    print(json.dumps({"status":"passed","sample_ids":ids,"max_abs_label_timing_deviation_s":result['max_abs_label_timing_deviation_s'],
                      "results_sha256":sha256(args.out/'results.json'),"cuda_initialized":False}))


if __name__=='__main__':
    main()
