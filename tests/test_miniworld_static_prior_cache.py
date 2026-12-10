"""CPU-only negative controls for an independent immutable train-prior sidecar."""
from __future__ import annotations
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import prepare_miniworld_static_prior_cache as cache


class Fixture:
    def __init__(self,root):
        self.root=Path(root);self.data=self.root/"data-run";self.out=self.root/"priors"
        (self.data/"cache").mkdir(parents=True)
        self.original=self.data/"cache/index.json";self.original.write_text("ORIGINAL CACHE MUST STAY IDENTICAL")
        self.inv={"manifest_sha256":"manifest","cache_index_sha256":cache.sha256(self.original),
            "cache_index":{"identity":{"vae_sha256":"vae"}},"data_rows":{},"cache_rows":{}}
        for sid,partition in (("a","train"),("b","train"),("held","dev"),("sealed","test")):
            self.inv["data_rows"][sid]={"sample_id":sid,"eval_partition":partition,"route":"route-"+sid,"recording_day":"day-"+sid,"sha256":"raw-"+sid}
            self.inv["cache_rows"][sid]={"sample_id":sid,"partition":partition,"sha256":"cache-"+sid}
        identity={"schema":"miniworld-static-prior-identity-v1","manifest_sha256":"manifest","cache_index_sha256":self.inv["cache_index_sha256"],
            "vae_sha256":"vae","training_sample_ids_sha256":cache.canonical_hash(["a","b"]),"training_windows":2,
            "code_sha256":{name:cache.sha256(ROOT/name) for name in cache.SOURCES}}
        self.plan={"schema":"miniworld-static-prior-cache-plan-v1","identity":identity,"identity_sha256":cache.canonical_hash(identity),"sample_ids":["a","b"]}
        self.loaded=[];self.encoded=[]
    def observe(self,data_run,inv,sid):
        if sid not in ("a","b"):raise AssertionError("Held-out image accessed")
        self.loaded.append(sid)
        frame=torch.full((256,448,3),0 if sid=="a" else 1,dtype=torch.uint8)
        return frame,torch.zeros(1,48,1,16,28)
    def encode(self,frame):
        self.encoded.append(int(frame[0,0,0]));value=torch.ones(cache.SHAPE)*float(frame[0,0,0]);value[:,:,:1]=0
        return value,.125
    def build(self,limit=None):
        with redirect_stdout(io.StringIO()):
            return cache.build_cache(self.out,self.data,self.plan,self.inv,encoder=self.encode,observation_loader=self.observe,limit=limit)


class StaticPriorCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def setUp(self):self.count=patch.object(cache,"EXPECTED_TRAIN_WINDOWS",2);self.count.start()
    def tearDown(self):self.count.stop()

    def test_partial_resume_then_frozen_complete_index_and_train_only_reader(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Fixture(folder);original=f.original.read_bytes()
            first=f.build(limit=1);self.assertEqual((first["status"],first["completed"]),("partial",1))
            with self.assertRaisesRegex(ValueError,"complete"):cache.static_prior_inventory(f.out,f.inv,["a","b"])
            second=f.build();self.assertEqual((second["status"],second["new_encodes"]),("complete",1))
            self.assertEqual(f.loaded,["a","b"]);self.assertEqual(f.encoded,[0,1]);self.assertEqual(f.original.read_bytes(),original)
            prior_inv=cache.static_prior_inventory(f.out,f.inv,["b","a"])
            self.assertEqual(set(prior_inv["samples"]),{"a","b"})
            self.assertEqual(cache.load_static_prior(f.out,prior_inv,"b").dtype,torch.float32)
            before=(f.out/"index.json").read_bytes();plan_before=(f.out/"plan.json").read_bytes()
            resumed=f.build();self.assertEqual(resumed["new_encodes"],0)
            self.assertEqual((f.out/"index.json").read_bytes(),before);self.assertEqual((f.out/"plan.json").read_bytes(),plan_before)
            for ids in (["a"],["a","a"],["a","held"],["a","sealed"]):
                with self.assertRaises(ValueError):cache.static_prior_inventory(f.out,f.inv,ids)
            with self.assertRaises(ValueError):cache.load_static_prior(f.out,prior_inv,"held")

    def test_file_or_frozen_index_mutation_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Fixture(folder);f.build();prior_inv=cache.static_prior_inventory(f.out,f.inv,["a","b"])
            index=f.out/"index.json";saved=index.read_bytes();index.write_bytes(saved+b" ")
            with self.assertRaisesRegex(ValueError,"index changed"):cache.load_static_prior(f.out,prior_inv,"a")
            index.write_bytes(saved)
            with (f.out/"samples/a.pt").open("ab") as file:file.write(b"changed")
            with self.assertRaisesRegex(ValueError,"hash changed"):cache.static_prior_inventory(f.out,f.inv,["a","b"])
            with self.assertRaisesRegex(ValueError,"bytes changed"):f.build()

    def test_orphan_after_file_commit_is_validated_and_recovered_without_reencoding(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Fixture(folder);f.build(limit=1);path=f.out/"index.json";index=json.loads(path.read_text())
            index["samples"]=[];index["windows"]={};cache.atomic_json(path,index)
            f.encoded.clear();f.loaded.clear();result=f.build()
            self.assertEqual((result["recovered"],result["new_encodes"]),(1,1));self.assertEqual(f.encoded,[1])
            self.assertEqual(f.loaded,["a","b"])

    def test_orphan_with_changed_source_identity_or_observation_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Fixture(folder);f.build(limit=1);path=f.out/"index.json";index=json.loads(path.read_text());index["samples"]=[];cache.atomic_json(path,index)
            sample_path=f.out/"samples/a.pt";payload=torch.load(sample_path,weights_only=True)
            payload["observed_rgb_sha256"]="wrong";torch.save(payload,sample_path)
            with self.assertRaisesRegex(ValueError,"observation"):f.build()

    def test_resume_rejects_changed_plan_source_cache_and_original_cache_output(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Fixture(folder);f.build(limit=1)
            changed=copy.deepcopy(f.plan);changed["other_setting"]=True
            with self.assertRaisesRegex(ValueError,"plan changed"):
                cache.build_cache(f.out,f.data,changed,f.inv,encoder=f.encode,observation_loader=f.observe)
            bad_inv=copy.deepcopy(f.inv);bad_inv["cache_index_sha256"]="changed"
            with self.assertRaisesRegex(ValueError,"original manifest/cache"):
                cache.build_cache(f.out,f.data,f.plan,bad_inv,encoder=f.encode,observation_loader=f.observe)
            with self.assertRaisesRegex(ValueError,"separate"):
                cache.build_cache(f.data/"cache/new-prior",f.data,f.plan,f.inv,encoder=f.encode,observation_loader=f.observe)
            self.assertFalse((f.data/"cache/new-prior").exists())

    def test_fp32_complete_prior_and_independent_seed_error_contract(self):
        seed=torch.zeros(1,48,1,16,28);good=torch.zeros(cache.SHAPE)
        self.assertEqual(cache.validate_prior(good,seed),0.)
        for bad in (good.bfloat16(),good[:,:,:2],torch.full_like(good,float("nan")),torch.full_like(good,.03)):
            with self.assertRaises(ValueError):cache.validate_prior(bad,seed)

    def test_load_observed_rejects_heldout_before_any_source_loader(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Fixture(folder)
            with patch.object(cache,"load_sample",side_effect=AssertionError("must not load heldout")):
                for sid in ("held","sealed"):
                    with self.assertRaises(ValueError):cache.load_observed(f.data,f.inv,sid)

    def test_reader_can_ignore_additional_dev_rows_but_never_return_them_to_training(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Fixture(folder);f.build();path=f.out/"index.json";index=json.loads(path.read_text())
            dev=copy.deepcopy(index["samples"][0]);source=f.inv["data_rows"]["held"]
            dev.update(sample_id="held",partition="dev",route=source["route"],recording_day=source["recording_day"],
                       source_npz_sha256=source["sha256"],source_cache_sha256=f.inv["cache_rows"]["held"]["sha256"],file="samples/held.pt")
            index["samples"].append(dev);cache.atomic_json(path,index)
            selected=cache.static_prior_inventory(f.out,f.inv,["a","b"])
            self.assertEqual(set(selected["samples"]),{"a","b"})
            with self.assertRaises(ValueError):cache.load_static_prior(f.out,selected,"held")


if __name__=="__main__":unittest.main(verbosity=2)
