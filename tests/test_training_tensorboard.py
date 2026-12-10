"""Verify real TensorBoard events, incremental import, and checkpoint sampling."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('tb_export', ROOT / 'scripts/export_training_tensorboard.py')
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)


class ExportChecks(unittest.TestCase):
    def test_common_hparams_schema_and_actual_learning_rates(self):
        coverage = {'train': {'scenes': 39, 'windows': 100}, 'val': {'scenes': 10, 'windows': 50}}
        nav = exporter.run_hparams({'settings': {'batch_size': 32, 'lr': .0001, 'epochs': 5},
                                   'coverage': coverage})
        visual = exporter.run_hparams({'config': {'batch_size': 32, 'learning_rate': .0002},
                                      'command': ['train', '--epochs', '1'],
                                      'coverage': {'train': {'scenes': 39, 'paired_frames': 80},
                                                   'val': {'scenes': 10, 'paired_frames': 40}}})
        self.assertEqual(nav.keys(), visual.keys())
        self.assertEqual(nav['initial_learning_rate'], .0001)
        self.assertEqual(visual['initial_learning_rate'], .0002)
        self.assertEqual(visual['planned_epochs'], 1)
        self.assertEqual(visual['train_samples'], 80)

    def test_incremental_events_checkpoint_and_partial_line(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source'
            source.mkdir()
            output = root / 'output'
            first = {'global_step': 20, 'phase': 'training', 'loss': 0.125,
                     'grad_norm': 2.5, 'at': '2026-12-03T10:00:00+00:00'}
            second = {'global_step': 40, 'phase': 'epoch_complete',
                      'validation_subset': {'top1_ADE_m': 1.25, 'oracle_minADE_m': 0.5},
                      'at': '2026-12-03T10:00:05+00:00'}
            log = source / 'metrics.jsonl'
            log.write_text(json.dumps(first) + '\n' + json.dumps(second))
            (source / 'run-start-0.json').write_text(json.dumps({
                'config': {'batch_size': 32, 'learning_rate': .0002},
                'coverage': {'train': {'scenes': 39}}}))
            torch.save({'global_step': 20, 'model': {'layer.weight': torch.arange(100, dtype=torch.float32)},
                        'optimizer': {'param_groups': [{'lr': .0002}]}}, source / 'last.pt')
            arguments = ['export', '--runs-root', str(root), '--output', str(output),
                         '--histogram-samples', '10', '--once']
            with patch.object(exporter, 'RUNS', {'sample': 'source'}), patch.object(sys, 'argv', arguments):
                exporter.main()
                state = json.loads((output / 'export-state.json').read_text())
                self.assertEqual(state['runs']['sample']['last_scalar_step'], 20)
                with log.open('a') as stream:
                    stream.write('\n')
                exporter.main()
                exporter.main()  # Clean restart does not append duplicate events.
            events = EventAccumulator(str(output / 'events/sample'), size_guidance={'scalars': 0, 'histograms': 0})
            events.Reload()
            loss = events.Scalars('train/loss')
            self.assertEqual([(x.step, x.value) for x in loss], [(20, .125)])
            self.assertEqual(events.Scalars('validation_selection/top1_ADE_m')[0].value, 1.25)
            self.assertEqual(events.Scalars('diagnostic_oracle/validation_selection/oracle_minADE_m')[0].value, .5)
            histogram = events.Histograms('weights_sampled/layer/weight')
            self.assertEqual(len(histogram), 1)
            self.assertEqual(histogram[0].step, 20)
            self.assertEqual(histogram[0].histogram_value.num, 10)
            self.assertEqual(histogram[0].histogram_value.max, 90)
            self.assertAlmostEqual(events.Scalars('optimizer/learning_rate_group_0')[0].value, .0002)
            plugin_tags = events.PluginTagToContent('hparams')
            self.assertIn('_hparams_/session_start_info', plugin_tags)
            self.assertNotIn('_hparams_/session_end_info', plugin_tags)

    def test_incomplete_record_stays_pending(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'metrics.jsonl'
            path.write_text('{"global_step":1}\n{"global_step":')
            rows = list(exporter.complete_rows(path, 0))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0][1]['global_step'], 1)
            self.assertEqual(rows[0][0], len('{"global_step":1}\n'))


if __name__ == '__main__':
    unittest.main()
