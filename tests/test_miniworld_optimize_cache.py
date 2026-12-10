"""CPU contracts for partition isolation, causal observations and atomic resume."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import torch
import prepare_miniworld_optimize_cache as cache


def fixture(run):
    (run / "data/samples").mkdir(parents=True)
    rows = []
    for index, part in enumerate(("train", "dev", "test")):
        sid = part + "-sample"
        row = {"sample_id": sid, "route": f"car|2018-01-0{index+1}--10-00-00",
               "recording_day": f"2018-01-0{index+1}", "split": "train" if part == "train" else "val",
               "eval_partition": part, "cutoff_timestamp_s": 1.3, "file": f"samples/{sid}.npz"}
        if part != "test":
            np.savez(run / "data" / row["file"], rgb=np.zeros((9,256,448,3),dtype=np.uint8),
                     history_rgb=np.zeros((4,256,448,3),dtype=np.uint8),
                     intrinsic=np.array([[350.,0.,224.],[0.,350.,128.],[0.,0.,1.]]),
                     history_timestamp_s=np.array([1.,1.1,1.2,1.3]),
                     history_speed_timestamp_s=np.array([.98,1.08,1.18,1.28]),
                     history_speed_mps=np.array([10.,11.,12.,13.]), cutoff_timestamp_s=np.array(1.3))
            row["sha256"] = cache.sha256(run / "data" / row["file"])
        else:
            # Deliberately absent: default preparation/loading must not open it.
            row["sha256"] = "a" * 64
        rows.append(row)
    cache.atomic_json(run / "data/manifest.json", {"status":"complete", "samples":rows})
    inv = cache.inventory(run, need_cache=False)
    identity = {"manifest_sha256": inv["manifest_sha256"], "code_sha256":{"encoder":"b"*64}, "vae_sha256":"c"*64}
    idx = cache.open_index(run / "cache/index.json", inv, identity, "complete", {"device":"cpu"})
    idx["uve_signature"] = {"contract":"fixture"}
    cache.atomic_json(run / "cache/index.json", idx)
    return inv, identity, idx


def payload(run, inv, identity, sid="train-sample", kind="complete"):
    row = inv["data_rows"][sid]; raw = cache.load_raw_sample(run,row)
    value = {key: val for key,val in raw.items() if key not in ("rgb","history_rgb")}
    value.update(cache_kind=kind, manifest_sha256=inv["manifest_sha256"],
                 cache_identity_sha256=cache.canonical_hash(identity),
                 uve_features=torch.zeros(4,384,16,28), depth_m=torch.ones(256,448))
    if kind == "complete":
        value.update(rgb=raw["rgb"], target_latents=torch.zeros(1,48,3,16,28),
                     initial_latent=torch.zeros(1,48,1,16,28), vae_seed_max_abs_error=0.)
    return value


class CacheContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_train_dev_inventory_loading_never_opens_test_and_has_required_CAN(self):
        with tempfile.TemporaryDirectory() as d:
            run=Path(d); inv,identity,idx=fixture(run)
            for sid in ("train-sample","dev-sample"):
                cache.commit_sample(run/f"cache/{sid}.pt",payload(run,inv,identity,sid),run/"cache/index.json",idx,inv)
            ready=cache.inventory(run,partitions={"train","dev"})
            self.assertEqual(ready["cache_index"]["complete_partitions"],["dev","train"])
            with patch.object(cache.np,"load",wraps=cache.np.load) as load:
                sample=cache.load_sample(run,ready,"train-sample")
                self.assertEqual(load.call_count,1)
                self.assertNotIn("test",str(load.call_args.args[0]))
                with self.assertRaisesRegex(ValueError,"access partitions"):
                    cache.load_sample(run,ready,"test-sample")
                self.assertEqual(load.call_count,1)
            torch.testing.assert_close(sample["history_speed_timestamp_s"],torch.tensor([.98,1.08,1.18,1.28],dtype=torch.float64))
            with self.assertRaisesRegex(ValueError,"incomplete"):
                cache.inventory(run,partitions={"test"})

    def test_same_day_or_route_cross_partition_is_rejected_without_sample_reads(self):
        with tempfile.TemporaryDirectory() as d:
            run=Path(d); fixture(run)
            p=run/"data/manifest.json"; manifest=json.loads(p.read_text())
            manifest["samples"][1]["recording_day"]=manifest["samples"][0]["recording_day"]
            cache.atomic_json(p,manifest)
            with self.assertRaisesRegex(ValueError,"crosses"):
                cache.inventory(run,need_cache=False)

    def test_resume_rejects_manifest_model_or_source_signature_changes(self):
        with tempfile.TemporaryDirectory() as d:
            run=Path(d); inv,identity,idx=fixture(run)
            self.assertEqual(cache.open_index(run/"cache/index.json",inv,identity,"complete")["identity"],identity)
            for key in ("manifest_sha256","vae_sha256","code_sha256"):
                changed=copy.deepcopy(identity); changed[key]="changed"
                with self.assertRaisesRegex(ValueError,"Refusing resume"):
                    cache.open_index(run/"cache/index.json",inv,changed,"complete")

    def test_committed_file_before_index_is_recovered_and_partial_temp_is_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            run=Path(d); inv,identity,idx=fixture(run)
            value=payload(run,inv,identity); path=run/"cache/train-sample.pt"
            cache.atomic_torch_save(path,value)
            path.with_name(path.name+".tmp").write_bytes(b"interrupted write")
            loaded=cache.recover_or_validate(path,run/"cache/index.json",idx,inv,inv["data_rows"]["train-sample"])
            self.assertEqual(loaded["sample_id"],"train-sample")
            self.assertEqual(len(idx["samples"]),1)
            self.assertEqual(json.loads((run/"cache/index.json").read_text())["samples"][0]["sha256"],cache.sha256(path))
            self.assertFalse(path.with_name(path.name+".tmp").exists())

    def test_changed_indexed_cache_and_missing_indexed_cache_fail(self):
        with tempfile.TemporaryDirectory() as d:
            run=Path(d); inv,identity,idx=fixture(run)
            path=run/"cache/train-sample.pt"
            cache.commit_sample(path,payload(run,inv,identity),run/"cache/index.json",idx,inv)
            path.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError,"missing or changed"):
                cache.recover_or_validate(path,run/"cache/index.json",idx,inv,inv["data_rows"]["train-sample"])
            path.unlink()
            with self.assertRaisesRegex(ValueError,"missing or changed"):
                cache.recover_or_validate(path,run/"cache/index.json",idx,inv,inv["data_rows"]["train-sample"])

    def test_changed_source_and_wrong_CAN_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            run=Path(d); inv,identity,idx=fixture(run)
            value=payload(run,inv,identity)
            value["history_speed_timestamp_s"][-1]=1.31
            with self.assertRaisesRegex(ValueError,"future"):
                cache.commit_sample(run/"cache/train-sample.pt",value,run/"cache/index.json",idx,inv)
            raw=run/"data"/inv["data_rows"]["train-sample"]["file"]
            raw.write_bytes(b"changed raw source")
            with self.assertRaisesRegex(ValueError,"hash changed"):
                cache.load_raw_sample(run,inv["data_rows"]["train-sample"])

    def test_UVE_resets_once_per_window_and_preserves_chronological_features(self):
        class FakeUVE:
            def __init__(self): self.resets=[]
            def reset(self,sid): self.resets.append(sid); self.count=0
            def step(self,frame,stamp,sid,fx):
                self.count+=1
                return {"features":torch.full((384,16,28),float(self.count)),
                        "depth_m":torch.ones(256,448),"reset_reason":"manual_reset" if self.count==1 else None}
        with tempfile.TemporaryDirectory() as d:
            run=Path(d); inv,identity,idx=fixture(run); uve=FakeUVE()
            for sid in ("train-sample","dev-sample"):
                raw=cache.load_raw_sample(run,inv["data_rows"][sid])
                result=cache.encode_uve(raw,uve,inv,idx["identity_sha256"],device="cpu")
                self.assertEqual(result["cache_kind"],"uve")
                self.assertNotIn("rgb",result)
                self.assertEqual(result["uve_features"][:,0,0,0].tolist(),[1.,2.,3.,4.])
            self.assertEqual(uve.resets,["train-sample","dev-sample"])

    def test_VAE_separately_encodes_observed_seed_and_rejects_precision_or_causality_changes(self):
        calls=[]
        def encode(vae,video):
            calls.append(video.shape[2]); count=1+(video.shape[2]-1)//4
            value=torch.zeros(1,48,count,16,28)
            if getattr(vae,"bad",False) and count>1: value[:,:,0]=1
            return value
        with tempfile.TemporaryDirectory() as d:
            run=Path(d); inv,identity,idx=fixture(run)
            raw=cache.load_raw_sample(run,inv["data_rows"]["train-sample"])
            staged=payload(run,inv,identity,kind="uve")
            with patch.dict(sys.modules,{"miniworld.vae.codec":SimpleNamespace(vae_encode=encode)}):
                out=cache.encode_vae(staged,raw,SimpleNamespace(dtype=torch.float32),device="cpu")
                self.assertEqual(calls,[9,1]); self.assertEqual(out["vae_seed_max_abs_error"],0.)
                with self.assertRaisesRegex(ValueError,"FP32"):
                    cache.encode_vae(staged,raw,SimpleNamespace(dtype=torch.bfloat16),device="cpu")
                with self.assertRaisesRegex(ValueError,"causality"):
                    cache.encode_vae(staged,raw,SimpleNamespace(dtype=torch.float32,bad=True),device="cpu")

    def test_reuse_restores_missing_CAN_and_requires_identical_train_source_and_cache_hash(self):
        with tempfile.TemporaryDirectory() as d:
            run=Path(d); inv,identity,idx=fixture(run); row=inv["data_rows"]["train-sample"]
            previous=payload(run,inv,identity)
            for field in ("history_speed_mps","history_speed_timestamp_s","cache_kind","cache_identity_sha256","manifest_sha256"):
                previous.pop(field)
            olddir=run/"legacy"; path=olddir/"train-sample.pt"; cache.atomic_torch_save(path,previous)
            old={"directory":olddir,"data_rows":{"train-sample":dict(row)},
                 "rows":{"train-sample":{"sample_id":"train-sample","partition":"train","file":path.name,"sha256":cache.sha256(path)}},
                 "index_sha256":"d"*64,"audit_sha256":"e"*64,"selection_sha256":"f"*64}
            value=cache.reuse_sample(run,inv,idx["identity_sha256"],row,old)
            self.assertEqual(value["cache_kind"],"complete")
            self.assertIn("history_speed_timestamp_s",value)
            torch.testing.assert_close(value["uve_features"],previous["uve_features"],rtol=0,atol=0)
            self.assertIsNone(cache.reuse_sample(run,inv,idx["identity_sha256"],inv["data_rows"]["dev-sample"],old))
            changed=copy.deepcopy(old); changed["data_rows"]["train-sample"]["sha256"]="a"*64
            self.assertIsNone(cache.reuse_sample(run,inv,idx["identity_sha256"],row,changed))
            old["rows"]["train-sample"]["sha256"]="b"*64
            with self.assertRaisesRegex(ValueError,"Historical cache file hash"):
                cache.reuse_sample(run,inv,idx["identity_sha256"],row,old)

    def test_historical_reuse_checks_encoder_and_codec_runtime_signatures(self):
        identity={"depthpro2_weights_sha256":"a","depthpro2_config_sha256":"b",
                  "code_sha256":{"scripts/depthpro2_streaming_uve.py":"c"},
                  "depthpro2_upstream_sha256":{"model.py":"d"},"vae_sha256":"e",
                  "runtime":{"torch":"torch-version","numpy":"numpy-version","python":"py-version","cuda":"cuda-version"}}
        old={"uve_signature":{"contract":"depthpro2-s-unbuffered-fp32-native-patch16-v1","frozen":True,
                "window":4,"max_gap_s":.2,"compute_precision":"fp32; autocast and TF32 disabled",
                "weights_sha256":"a","config_sha256":"b","implementation_sha256":"c","upstream_sha256":{"model.py":"d"}},
             "vae_sha256":"e","environment":{"miniworld_revision":cache.PIN,"python":"py-version","cuda":"cuda-version",
                "versions":{"torch":"torch-version","numpy":"numpy-version"}}}
        cache.verify_reuse_signature(old,identity)
        changed=copy.deepcopy(old); changed["uve_signature"]["window"]=1
        with self.assertRaisesRegex(ValueError,"UVE signature"): cache.verify_reuse_signature(changed,identity)
        changed=copy.deepcopy(old); changed["environment"]["versions"]["torch"]="different"
        with self.assertRaisesRegex(ValueError,"VAE weight/runtime"): cache.verify_reuse_signature(changed,identity)


if __name__=="__main__": unittest.main(verbosity=2)
