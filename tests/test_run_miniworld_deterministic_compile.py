"""CPU launch-contract tests; synthetic torch modules, no evaluator or GPU runs.

These tests verify the wrapper's checks and recorded envelope. They do not
establish actual Python hash-seed startup state or compiler numerical parity.
"""
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_miniworld_deterministic_compile as launcher


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class LaunchContractTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.experiment = self.root / "runs/miniworld-optimize-20261207"
        self.cache = self.experiment / "deterministic-compiler-cache"
        self.out = self.experiment / "new output"
        self.launch = self.out.with_name(self.out.name + ".launch.json")
        self.entry = self.root / "scripts/diagnose_miniworld_partition_parity.py"
        self.entry.parent.mkdir(parents=True)
        self.entry.write_text("# synthetic developer-only entry; never executed\n")
        self.env = {
            "PYTHONHASHSEED": "17", "TORCHINDUCTOR_DETERMINISTIC": "1",
            "TORCHINDUCTOR_CACHE_DIR": str(self.cache / "inductor"),
            "TRITON_CACHE_DIR": str(self.cache / "triton"),
        }
        self.config = ModuleType("torch._inductor.config")
        self.config.deterministic = True
        self.config.__file__ = str(self.root / "config.py")
        Path(self.config.__file__).write_text("deterministic = True\n")
        heuristics = ModuleType("torch._inductor.runtime.triton_heuristics")
        heuristics.__file__ = str(self.root / "triton_heuristics.py")
        Path(heuristics.__file__).write_text("# synthetic compiler source fixture\n")
        torch = ModuleType("torch")
        torch.__path__ = []
        torch.__version__ = "cpu-test-fixture"
        torch.cuda = SimpleNamespace(is_initialized=lambda: False)
        inductor = ModuleType("torch._inductor")
        inductor.__path__ = []
        runtime = ModuleType("torch._inductor.runtime")
        runtime.__path__ = []
        torch._inductor = inductor
        inductor.config = self.config
        inductor.runtime = runtime
        runtime.triton_heuristics = heuristics
        self.modules = {m.__name__: m for m in
                        (torch, inductor, runtime, self.config, heuristics)}

    @contextmanager
    def execution(self, *, env=None, args=None, callback=None):
        argv = [str(ROOT / "scripts/run_miniworld_deterministic_compile.py"),
                self.entry.name, "--out", str(self.out)]
        if args is not None:
            argv = [argv[0], *args]
        with ExitStack() as stack:
            stack.enter_context(patch.object(launcher, "ROOT", self.root))
            stack.enter_context(patch.object(launcher, "CACHE", self.cache))
            stack.enter_context(patch.object(sys, "argv", argv))
            stack.enter_context(patch.dict(os.environ, self.env if env is None else env,
                                           clear=True))
            stack.enter_context(patch.dict(sys.modules, self.modules))
            called = stack.enter_context(patch.object(launcher.runpy, "run_path",
                                                      side_effect=callback))
            yield called

    def test_wrong_or_missing_environment_rejected_before_entry(self):
        for key in self.env:
            for missing in (False, True):
                env = dict(self.env)
                if missing:
                    del env[key]
                else:
                    env[key] += "-wrong"
                with self.subTest(key=key, missing=missing), self.execution(env=env) as called:
                    with self.assertRaisesRegex(ValueError, "environment before process startup"):
                        launcher.main()
                    called.assert_not_called()
                    self.assertFalse(self.launch.exists())

    def test_unapproved_entry_or_ambiguous_out_rejected(self):
        variants = [
            ["other.py", "--out", str(self.out)],
            ["scripts/" + self.entry.name, "--out", str(self.out)],
            [self.entry.name, "--out", str(self.out), "--out", str(self.out)],
            [self.entry.name, "--out=" + str(self.out)],
        ]
        for args in variants:
            with self.subTest(args=args), self.execution(args=args) as called:
                with self.assertRaises(ValueError):
                    launcher.main()
                called.assert_not_called()
                self.assertFalse(self.launch.exists())

    def test_outside_output_and_symlink_escape_rejected(self):
        self.experiment.mkdir(parents=True)
        outside = self.root / "outside"
        outside.mkdir()
        (self.experiment / "escape").symlink_to(outside, target_is_directory=True)
        for out in (outside / "run", self.experiment / "escape/run",
                    self.root / "runs/miniworld-optimize-20261207-other/run"):
            with self.subTest(out=out), self.execution(args=[self.entry.name, "--out", str(out)]) as called:
                with self.assertRaisesRegex(ValueError, "outside experiment"):
                    launcher.main()
                called.assert_not_called()

    def test_existing_output_preserved_and_rejected(self):
        self.out.mkdir(parents=True)
        marker = self.out / "evidence.bin"
        marker.write_bytes(b"original-evidence")
        with self.execution() as called:
            with self.assertRaisesRegex(FileExistsError, "Preserve every launch"):
                launcher.main()
            called.assert_not_called()
        self.assertEqual(marker.read_bytes(), b"original-evidence")
        self.assertFalse(self.launch.exists())

    def test_prior_launch_preserved_even_when_output_missing(self):
        self.launch.parent.mkdir(parents=True)
        original = b'{"status":"failed","preserve":true}\n'
        self.launch.write_bytes(original)
        with self.execution() as called:
            with self.assertRaisesRegex(FileExistsError, "Preserve every launch"):
                launcher.main()
            called.assert_not_called()
        self.assertEqual(self.launch.read_bytes(), original)
        self.assertFalse(self.out.exists())

    def test_installed_compiler_must_report_deterministic(self):
        self.config.deterministic = False
        with self.execution() as called:
            with self.assertRaisesRegex(ValueError, "ignored deterministic mode"):
                launcher.main()
            called.assert_not_called()
        self.assertFalse(self.launch.exists())

    def test_completed_envelope_binds_actual_sources_env_and_forwarded_argv(self):
        def entry(path, *, run_name):
            self.assertEqual(path, str(self.entry))
            self.assertEqual(run_name, "__main__")
            self.assertEqual(sys.argv, [str(self.entry), "--out", str(self.out)])
            self.assertEqual(json.loads(self.launch.read_text())["status"], "running")
        with self.execution(callback=entry) as called:
            launcher.main()
            called.assert_called_once()
        record = json.loads(self.launch.read_text())
        self.assertEqual(record["status"], "complete")
        self.assertEqual(record["schema"], "miniworld-deterministic-compiler-launch-v1")
        self.assertEqual(record["entry"], str(self.entry.relative_to(self.root)))
        self.assertEqual(record["output"], str(self.out.relative_to(self.root)))
        self.assertEqual(record["entry_sha256"], digest(self.entry))
        self.assertEqual(record["wrapper_sha256"], digest(launcher.__file__))
        self.assertEqual(record["compiler_source_sha256"], {
            m.__file__: digest(m.__file__) for m in
            (self.config, self.modules["torch._inductor.runtime.triton_heuristics"])})
        self.assertEqual(record["environment"], self.env)
        self.assertTrue(record["inductor_deterministic"])
        self.assertTrue(record["inductor_deterministic_after_entry"])
        self.assertFalse(record["cuda_initialized_before_entry"])
        self.assertIn("finished_utc", record)
        self.assertFalse(self.launch.with_suffix(".json.tmp").exists())

    def test_entry_error_is_propagated_and_failure_record_finalized(self):
        with self.execution(callback=RuntimeError("synthetic evaluator failure")):
            with self.assertRaisesRegex(RuntimeError, "synthetic evaluator failure"):
                launcher.main()
        record = json.loads(self.launch.read_text())
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["error_type"], "RuntimeError")
        self.assertEqual(record["error"], "synthetic evaluator failure")
        self.assertEqual(record["environment"], self.env)
        self.assertIn("finished_utc", record)
        self.assertFalse(self.launch.with_suffix(".json.tmp").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
