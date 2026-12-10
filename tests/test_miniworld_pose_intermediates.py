"""CPU controls for using one precision API and restoring runtime flags."""
from pathlib import Path
import sys
import unittest
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"scripts"))
from export_miniworld_pose_intermediates import flags, select_matmul_precision, restore_matmul_precision


class PrecisionControls(unittest.TestCase):
    def test_each_arm_can_read_precision_and_restore_without_legacy_API(self):
        original=flags()
        try:
            for _ in range(2):
                for arm in ("cpu","cuda_original","cuda_tf32_disabled"):
                    current=select_matmul_precision(arm,original)
                    self.assertEqual(current["cuda_matmul_fp32_precision"],
                        "ieee" if arm=="cuda_tf32_disabled" else original["cuda_matmul_fp32_precision"])
                    for key in ("global_fp32_precision","cudnn_conv_fp32_precision","NVIDIA_TF32_OVERRIDE"):
                        self.assertEqual(current[key],original[key])
        finally:
            restore_matmul_precision(original)
        self.assertEqual(flags(),original)

    def test_exception_path_restores_precision_and_invalid_arm_has_no_mutation(self):
        original=flags()
        try:
            with self.assertRaisesRegex(RuntimeError,"simulated"):
                try:
                    select_matmul_precision("cuda_tf32_disabled",original)
                    raise RuntimeError("simulated compute failure")
                finally:
                    restore_matmul_precision(original)
            self.assertEqual(flags(),original)
            with self.assertRaises(ValueError):select_matmul_precision("uncontrolled",original)
            self.assertEqual(flags(),original)
        finally:
            restore_matmul_precision(original)


if __name__=="__main__":unittest.main(verbosity=2)
