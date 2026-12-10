"""Bounded CPU protocol tests; no CUDA streams or inference are mocked/run."""
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'source/MiniWorld')]
import benchmark_miniworld_overlapped_residual as bench


def raw_rows():
    rows=[];outputs={}
    for entry in bench.interleaved_schedule(['a','b','c','d']):
        key=(entry['sample_id'],entry['repetition'],entry['arm'])
        rgb=np.full((9,2,2,3),ord(entry['sample_id']),dtype=np.uint8)
        latent=np.full((1,2,3,2,2),ord(entry['sample_id']),dtype=np.float32)
        outputs[key]=(rgb,latent)
        rows.append({**entry,'timing':{'generation_seconds':2. if entry['arm']=='serial_bf16' else 1.,
                                      'model_gpu_seconds':[700.,700.],'decode_gpu_seconds':[900.,900.]}})
    return rows,outputs


class ProtocolTests(unittest.TestCase):
    def test_counterbalanced_exactly_24_predictions_three_per_arm_per_window(self):
        ids=['a','b','c','d'];schedule=bench.interleaved_schedule(ids)
        self.assertEqual(len(schedule),24)
        self.assertEqual(len({(r['sample_id'],r['repetition'],r['arm']) for r in schedule}),24)
        for i,sid in enumerate(ids):
            for rep in range(3):
                group=[r for r in schedule if r['sample_id']==sid and r['repetition']==rep]
                self.assertEqual([r['arm'] for r in group],list(bench.ARMS if (i+rep)%2==0 else bench.ARMS[::-1]))
                self.assertEqual([r['order_in_pair'] for r in group],[0,1])
        for selected in ([],['a']*4,['a','b','c']):
            with self.assertRaises(ValueError):bench.interleaved_schedule(selected)

    def test_all_four_parities_required_before_measurements_and_serial_rgb_may_differ(self):
        ids=['a','b','c','d'];rows=[{'sample_id':sid,'rgb_exact':True,'latent_exact':True} for sid in ids]
        bench.require_four_parities(rows,ids,rgb_required=True)
        changed=copy.deepcopy(rows);changed[1]['rgb_exact']=False
        with self.assertRaises(bench.BenchmarkFailure) as error:bench.require_four_parities(changed,ids,rgb_required=True)
        self.assertEqual(error.exception.status,'failed_parity')
        bench.require_four_parities(changed,ids,rgb_required=False)
        for mode in ('missing','duplicate','order','latent'):
            changed=copy.deepcopy(rows)
            if mode=='missing':changed.pop()
            elif mode=='duplicate':changed[3]=changed[0]
            elif mode=='order':changed.reverse()
            else:changed[2]['latent_exact']=False
            with self.subTest(mode=mode),self.assertRaises(bench.BenchmarkFailure):
                bench.require_four_parities(changed,ids,rgb_required=False)

    def test_every_saved_repetition_reopened_and_mismatch_cannot_pass(self):
        rows,outputs=raw_rows();reads=[]
        def read(row):
            key=(row['sample_id'],row['repetition'],row['arm']);reads.append(key);return outputs[key]
        report=bench.repeat_report(rows,read)
        self.assertEqual(len(reads),24);self.assertEqual(len(set(reads)),24)
        self.assertEqual(len(report['pairs']),12);self.assertEqual(len(report['repetitions']),16)
        self.assertTrue(report['all_pairs_exact']);self.assertTrue(report['all_repetitions_exact'])
        outputs['d',2,'overlap_bf16'][0][0,0,0,0]+=1
        report=bench.repeat_report(rows,read)
        self.assertFalse(report['all_pairs_exact']);self.assertFalse(report['all_repetitions_exact'])
        self.assertEqual(report['pairs'][-1]['rgb_max_abs_0_255'],1)
        for changed in (rows[:-1],[*rows[:-1],rows[0]]):
            with self.assertRaises(ValueError):bench.repeat_report(changed,read)

    def test_latent_difference_rejected_even_when_rgb_equal(self):
        rows,outputs=raw_rows();outputs['a',0,'overlap_bf16'][1][0,0,1,0,0]+=.25
        report=bench.repeat_report(rows,lambda r:outputs[r['sample_id'],r['repetition'],r['arm']])
        self.assertFalse(report['all_pairs_exact']);self.assertTrue(report['pairs'][0]['rgb_exact'])
        self.assertEqual(report['pairs'][0]['latent_max_abs'],.25)

    def test_no_compilation_or_unwarmed_graphs_allowed_in_steady(self):
        bench.require_steady_graphs(29,29,29)
        for values in ((0,0,0),(29,28,29),(29,29,30),(-1,-1,-1)):
            with self.subTest(values=values),self.assertRaises(bench.BenchmarkFailure) as error:
                bench.require_steady_graphs(*values)
            self.assertEqual(error.exception.status,'failed_compilation')

    def test_summary_uses_wall_not_sum_of_gpu_events(self):
        rows,_=raw_rows();summary=bench.timing_summary(rows)
        self.assertEqual(summary['serial_bf16']['p50_generation_s'],2.)
        self.assertEqual(summary['overlap_bf16']['p95_generation_s'],1.)
        self.assertEqual(summary['paired_overlap_minus_serial_wall_s']['median'],-1.)
        with self.assertRaises(ValueError):bench.timing_summary(rows[:-1])
        rows[0]['timing']['generation_seconds']=float('nan')
        with self.assertRaises(ValueError):bench.timing_summary(rows)

    def test_metadata_pending_never_loads_cache_or_initializes_models(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);manifest=root/'data/manifest.json';manifest.parent.mkdir();manifest.write_text('{}')
            inv={'manifest_path':str(manifest)}
            pending={'status':'pending_reference','ready_for_gpu':False,'missing':['audit.json']}
            argv=['benchmark','--reference',str(root/'reference'),'--data-run',str(root),
                  '--out',str(root/'out'),'--metadata-only']
            def reference(*args,**kwargs):
                self.assertTrue(kwargs['allow_pending']);self.assertFalse(torch.is_grad_enabled())
                self.assertFalse(torch.is_inference_mode_enabled());return pending
            with patch.object(sys,'argv',argv),patch.object(bench,'inventory',return_value=inv) as inventory,\
                    patch.object(bench,'newdev_ids',return_value=[]),patch.object(bench,'read_reference',side_effect=reference),\
                    patch.object(bench,'setup',side_effect=AssertionError('CUDA setup')),\
                    patch.object(bench,'load_sample',side_effect=AssertionError('sample payload read')),\
                    patch.object(bench,'MotionEngine',side_effect=AssertionError('model load')):
                stream=io.StringIO()
                with redirect_stdout(stream):bench.main()
                output=json.loads(stream.getvalue())
                inventory.assert_called_once_with(root,partitions={'dev'})
                self.assertFalse(output['ready_for_gpu']);self.assertTrue(output['actual_GPU_pending'])
                self.assertEqual(output['measured_outputs'],24);self.assertFalse(output['cuda_initialized'])
                self.assertFalse((root/'out').exists())


if __name__=='__main__':
    torch.set_num_threads(1);unittest.main(verbosity=2)
