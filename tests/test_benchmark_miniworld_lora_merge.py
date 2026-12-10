"""CPU regression for model construction inside the benchmark's outer context."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import torch
from torch import nn
import benchmark_miniworld_lora_merge as benchmark


class ReachedModelConstruction(Exception):pass


class BenchmarkContextTests(unittest.TestCase):
    def test_entrypoint_constructs_versioned_parameters_without_grad_or_cuda(self):
        """Exercise main's actual decorator, stopping before any real GPU loader."""
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);reference=root/"reference";reference.mkdir()
            files={"plan":"plan.json","results":"results.json","rows":"rows.jsonl",
                   "inputs":"input-files.json","prior_encodings":"prior-encodings.json"}
            for name in files.values():(reference/name).write_text("{}")
            audit={"status":"passed","source_sha256":{key:benchmark.sha256(reference/name) for key,name in files.items()}}
            (reference/"audit.json").write_text(json.dumps(audit))
            manifest=root/"manifest.json";manifest.write_text("{}")
            ids=["one","two","three","four"]
            inv={"manifest_path":str(manifest),"data_rows":{sid:{"route":sid} for sid in ids}}
            selected={"plan":{"preview_ids":ids},"identity":{},"candidate":{}}
            def construct(_):
                self.assertFalse(torch.is_grad_enabled())
                self.assertFalse(torch.is_inference_mode_enabled())
                model=nn.Linear(2,3)
                before=benchmark.parameter_versions(model)
                self.assertEqual(len(before),2)
                model.weight.add_(1)
                after=benchmark.parameter_versions(model)
                self.assertEqual(before[0][1],after[0][1])
                self.assertEqual(before[0][2]+1,after[0][2])
                raise ReachedModelConstruction
            argv=["benchmark_miniworld_lora_merge.py","--reference",str(reference),
                  "--data-run",str(root),"--out",str(root/"output")]
            with patch.object(sys,"argv",argv),patch.object(benchmark,"inventory",return_value=inv),\
                    patch.object(benchmark,"newdev_ids",return_value=ids),\
                    patch.object(benchmark,"read_reference",return_value=selected),\
                    patch.object(benchmark,"SOURCES",()),patch.object(benchmark,"setup"),\
                    patch.object(benchmark,"MotionEngine",side_effect=construct):
                with self.assertRaises(ReachedModelConstruction):benchmark.main()
            self.assertFalse(torch.cuda.is_initialized())
            # main's context manager also restores the caller's autograd mode.
            self.assertTrue(torch.is_grad_enabled())

    def test_independent_audit_binds_all_five_current_reference_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            files={"plan":"plan.json","results":"results.json","rows":"rows.jsonl",
                   "inputs":"input-files.json","prior_encodings":"prior-encodings.json"}
            for name in files.values():(root/name).write_text(name)
            audit={"status":"passed","source_sha256":{key:benchmark.sha256(root/name) for key,name in files.items()}}
            benchmark.validate_reference_audit(root,audit)
            for key,name in files.items():
                path=root/name;path.write_text("changed")
                with self.subTest(key=key),self.assertRaisesRegex(ValueError,key):benchmark.validate_reference_audit(root,audit)
                path.write_text(name)


if __name__=="__main__":unittest.main(verbosity=2)
