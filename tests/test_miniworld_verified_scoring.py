"""CPU-only contracts for the saved-result scorer; no metric/model loading."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import score_miniworld_verified_online as s


def prediction(sequence=1, epoch=2, route='car|2018-08-08--10-00-00', frame=40):
    return {
        'id': f'e{epoch:05d}-s{sequence:06d}', 'epoch': epoch, 'sequence': sequence,
        'clip': 'day', 'route': route, 'frame_index': frame,
        'source_timestamp_s': 100., 'source_elapsed_s': frame / 20.,
        'input_history_timestamps_s': [99.7, 99.8, 99.9, 100.],
        'input_can_timestamps_s': [99.69, 99.79, 99.89, 99.99],
        'history_frame_indices': [frame-i for i in (6, 4, 2, 0)],
        'driver_history_frame_indices': [frame-i for i in (30, 20, 10, 0)],
        'driver': {'history_timestamp_s': [98.5, 99., 99.5, 100.],
                   'speed_timestamp_s': [98.49, 98.99, 99.49, 99.99]},
        'anchor_clock': {'pause_total_seconds': 0., 'source_due_at_unix': 2000.},
        'input_captured_at_unix': 2000., 'produced_at_unix': 2000.89,
        'evaluation_admitted': True, 'evaluation_admission_reason': 'admitted',
        'timing': {'end_to_end_seconds': .9}, 'feature_trace': {},
        'raw_sha256': 'unused', 'evaluation_plan_sha256': 'unused',
    }


def arrival(p, dt=.1):
    return {'epoch': p['epoch'], 'clip': p['clip'], 'route': p['route'],
            'frame_index': p['frame_index'] + round(dt * 20),
            'timestamp_s': p['source_timestamp_s'] + dt,
            'captured_monotonic': 1000. + dt, 'source_due_monotonic': 1000. + dt,
            'captured_at_unix': 2000. + dt, 'source_due_at_unix': 2000. + dt,
            'pause_total_seconds': 0.}


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def evaluation(p, value):
    metric = {'ssim': value, 'lpips': value, 'psnr_db': value}
    frames = [{'frame_index': p['frame_index'] + (j + 1) * 2,
               'metrics': {'model': metric, 'repeat_current': metric},
               'timeliness_eligible': True, 'publication_late': True,
               'publish_lateness_ms': 50.} for j in range(8)]
    timing = [{'timeliness_eligible': True, 'publication_late': j == 0,
               'publish_lateness_ms': 250. if j == 0 else 0.} for j in range(8)]
    return {**{k: p[k] for k in ('id', 'sequence', 'epoch', 'clip', 'route')},
            'anchor_frame_index': p['frame_index'], 'anchor_elapsed_s': p['source_elapsed_s'],
            'video_status': 'paired', 'trajectory_status': 'paired', 'status': 'paired',
            'video': {'model': metric, 'repeat_current': metric, 'delta': metric},
            'frames': frames, 'timing': {'scoring_seconds': .01},
            'trajectory': {**{k: value for k in ('top1_ade_m', 'top1_fde_m', 'baseline_ade_m', 'baseline_fde_m')},
                           'top1_per_horizon_error_m': [value] * 8,
                           'reference_xy_m': [[0., 0.] for _ in range(8)],
                           'baseline_xy_m': [[value, 0.] for _ in range(8)],
                           'timeliness': timing}}


class PredictionValidationTests(unittest.TestCase):
    def test_valid_observation_and_future_rejection(self):
        p = prediction(); s.validate_prediction(p)
        p['input_history_timestamps_s'][-1] = 100.01
        with self.assertRaises(ValueError): s.validate_prediction(p)

    def test_history_frame_and_record_id_mismatch(self):
        for key, value in [('history_frame_indices', [34, 36, 39, 40]), ('id', 'wrong')]:
            with self.subTest(key=key):
                p = prediction(); p[key] = value
                with self.assertRaises(ValueError): s.validate_prediction(p)

    def test_nonfinite_anchor_rejected(self):
        p = prediction(); p['source_timestamp_s'] = float('nan')
        with self.assertRaises(ValueError): s.validate_prediction(p)

    def test_can_must_precede_each_history_frame(self):
        for field in ('video', 'driver'):
            with self.subTest(field=field):
                p = prediction()
                if field == 'video': p['input_can_timestamps_s'][0] = 99.75
                else: p['driver']['speed_timestamp_s'][0] = 98.75
                with self.assertRaises(ValueError): s.validate_prediction(p)

    def test_history_endpoint_must_be_anchor(self):
        p = prediction(); p['source_timestamp_s'] = 100.1
        with self.assertRaises(ValueError): s.validate_prediction(p)


class TargetArrivalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name); self.p = prediction()
        put(self.run / 'epochs/e00002.json', {'epoch': 2, 'state': 'open', 'reached_frame_index': 40})

    def save(self, row):
        put(self.run / 'arrivals/e00002' / f'{row["frame_index"]:06d}.json', row)

    def test_future_waits_then_exact_pairs(self):
        self.assertEqual(s.target_arrivals(self.run, self.p, [.1])[0], 'waiting')
        self.save(arrival(self.p))
        state, rows, _ = s.target_arrivals(self.run, self.p, [.1])
        self.assertEqual((state, rows[0]['frame_index']), ('paired', 42))

    def test_missing_after_reached_or_closed(self):
        for state, reached in [('open', 44), ('closed', 40)]:
            with self.subTest(state=state):
                put(self.run / 'epochs/e00002.json', {'epoch': 2, 'state': state, 'reached_frame_index': reached})
                self.assertEqual(s.target_arrivals(self.run, self.p, [.1])[0], 'missing')

    def test_all_targets_required_no_partial_pair(self):
        self.save(arrival(self.p))
        state, rows, _ = s.target_arrivals(self.run, self.p, [.1, .2])
        self.assertEqual((state, rows), ('waiting', []))

    def test_identity_tolerance_and_replay_deadline_rejected(self):
        for key, value in [('epoch', 3), ('clip', 'night'), ('route', 'other'),
                           ('timestamp_s', 100.126), ('captured_monotonic', 1000.09)]:
            with self.subTest(key=key):
                row = arrival(self.p); row[key] = value; self.save(row)
                with self.assertRaises(ValueError): s.target_arrivals(self.run, self.p, [.1])

    def test_nonfinite_target_clock_is_not_paired(self):
        for key in ('timestamp_s', 'captured_monotonic', 'source_due_monotonic'):
            with self.subTest(key=key):
                row = arrival(self.p); row[key] = float('nan'); self.save(row)
                with self.assertRaises(ValueError): s.target_arrivals(self.run, self.p, [.1])

    def test_update_does_not_read_trajectory_labels_before_arrival(self):
        p = self.p
        put(self.run / 'predictions' / (p['id'] + '.json'), p)
        put(self.run / 'publication' / (p['id'] + '.json'), {
            'cutoff_to_publish_seconds': .9, 'json_publication_seconds': .01})
        scorer = s.Scorer.__new__(s.Scorer); scorer.run = self.run
        with patch.object(s, 'trajectory_reference', side_effect=AssertionError('early label read')):
            result = scorer.update(p)
        self.assertEqual(result['status'], 'waiting')
        self.assertEqual(result['trajectory_status'], 'waiting')
        self.assertTrue(result['prediction_expired'])


class SummaryTests(unittest.TestCase):
    def test_lateness_and_pause_exclusion(self):
        p = prediction(); a = arrival(p)
        value = s.latency(p, {'published_at_unix': 2000.3}, a, .1)
        self.assertAlmostEqual(value['publish_lateness_ms'], 200.)
        self.assertTrue(value['timeliness_eligible'])
        a['pause_total_seconds'] = 3.
        self.assertFalse(s.latency(p, {'published_at_unix': 2000.3}, a, .1)['timeliness_eligible'])
        early = s.latency(p, {'published_at_unix': 2000.}, a, .1)
        self.assertEqual(early['publish_lateness_ms'], 0.)
        self.assertAlmostEqual(early['publish_margin_ms'], 100.)

    def summarize(self, predictions, rows):
        with tempfile.TemporaryDirectory() as tmp:
            s.summarize(Path(tmp), predictions, rows)
            return json.loads((Path(tmp) / 'evaluation-summary.json').read_text())

    def test_route_equal_weight_not_window_weight_and_pause_count(self):
        a, b, c = prediction(1), prediction(2, frame=120), prediction(3, route='car|2018-08-09--10-00-00')
        rows = [evaluation(a, 1.), evaluation(b, 3.), evaluation(c, 10.)]
        rows[0]['frames'][0]['timeliness_eligible'] = False
        summary = self.summarize([a, b, c], rows)
        self.assertEqual(summary['video']['model']['lpips'], 6.)
        self.assertEqual(summary['trajectory']['top1_ade_m'], 6.)
        self.assertEqual(summary['timing']['per_horizon'][0]['n'], 2)
        self.assertEqual(summary['counts']['unique_windows'], 3)

    def test_duplicate_route_anchor_not_reweighted(self):
        a, b = prediction(1), prediction(2, frame=120)
        replay = prediction(3, epoch=3)
        # Defensive scorer must deduplicate even if producer admission was wrong.
        summary = self.summarize([a, b, replay], [evaluation(a, 1.), evaluation(b, 3.), evaluation(replay, 1.)])
        self.assertEqual(summary['counts']['unique_windows'], 2)
        self.assertEqual(summary['video']['model']['lpips'], 2.)
        self.assertEqual(summary['routes'][0]['unique_windows'], 2)

    def test_trajectory_curve_route_weights_and_worst_window_order(self):
        a, b = prediction(1), prediction(2, frame=120)
        c = prediction(3, route='car|2018-08-09--10-00-00')
        repeat = prediction(4, epoch=3)
        rows = [evaluation(a, 1.), evaluation(b, 3.), evaluation(c, 10.)]
        for row, xy, norm, delta in zip(rows, [(3., 4.), (0., 1.), (-6., 8.)], [5., 1., 10.], [.25, -.25, 0.]):
            row['trajectory'].update(baseline_xy_m=[list(xy) for _ in range(8)],
                                     baseline_ade_m=norm, baseline_fde_m=norm)
            row['video']['delta'] = {'lpips': delta, 'ssim': 0., 'psnr_db': 0.}
        # A later replay must not change the curve, failure count or worst ordering.
        summary = self.summarize([a, b, c, repeat], rows + [evaluation(repeat, 100.)])
        curve = summary['trajectory']['per_horizon']
        self.assertEqual([x['horizon_s'] for x in curve], [i / 2 for i in range(1, 9)])
        self.assertEqual([x['top1_error_m'] for x in curve], [6.] * 8)
        self.assertEqual([x['baseline_error_m'] for x in curve], [6.5] * 8)
        self.assertEqual([x['id'] for x in summary['worst_trajectory']], [b['id'], c['id'], a['id']])
        self.assertEqual([x['delta_ade_m'] for x in summary['worst_trajectory']], [2., 0., -4.])
        first, second = summary['routes']
        self.assertEqual(first['trajectory_worse_than_baseline_windows'], 1)
        self.assertEqual(first['video_worse_than_baseline_windows'], 1)
        self.assertEqual(first['trajectory_ade_delta_range'], [-4., 2.])
        self.assertEqual(second['trajectory_worse_than_baseline_windows'], 0)
        self.assertEqual(second['video_worse_than_baseline_windows'], 0)
        self.assertEqual(summary['counts']['aggregate_duplicate_records_excluded'], 1)

    def test_excluded_producer_duplicate_counts_without_quality_row(self):
        a = prediction(1); replay = prediction(2, epoch=3)
        replay.update(evaluation_admitted=False, evaluation_admission_reason='repeated_route_anchor')
        summary = self.summarize([a, replay], [evaluation(a, 1.)])
        self.assertEqual(summary['counts']['repeated_windows'], 1)
        self.assertEqual(summary['counts']['paired_video'], 1)
        self.assertEqual(summary['timing']['end_to_end_seconds']['n'], 2)

    def test_display_horizon_delay_and_driver_pause_exclusion(self):
        a, b = prediction(1), prediction(2, epoch=3, route='car|2018-08-09--10-00-00')
        rows = [evaluation(a, 1.), evaluation(b, 3.)]
        rows[1]['trajectory']['timeliness'][0]['timeliness_eligible'] = False
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for p in (a, b):
                first = dict(arrival(p), frame_index=2, captured_at_unix=1998.1)
                put(run / 'arrivals' / f'e{p["epoch"]:05d}' / '000002.json', first)
                for j in range(8):
                    row = arrival(p, (j + 1) / 10)
                    put(run / 'arrivals' / f'e{p["epoch"]:05d}' / f'{row["frame_index"]:06d}.json', row)
                put(run / 'publication' / (p['id'] + '.json'), {
                    'published_at_unix': 2000.9, 'cutoff_to_publish_seconds': .9})
            acks = [dict(epoch=a['epoch'], sequence=a['sequence'], future_frame_index=1,
                         browser_display_server_estimate_unix=2000.25, clock_uncertainty_ms=2.),
                    dict(epoch=b['epoch'], sequence=b['sequence'], future_frame_index=1,
                         browser_display_server_estimate_unix=2000.05, clock_uncertainty_ms=5.)]
            # Only the first acknowledgement for one prediction is counted.
            acks.append(dict(acks[0], browser_display_server_estimate_unix=2010.))
            # A second-frame ACK must never be borrowed by the first horizon.
            acks.append(dict(acks[0], future_frame_index=2, browser_display_server_estimate_unix=2000.3))
            # Legacy output ACKs and invalid frame numbers do not prove a frame display.
            acks.insert(0, dict(epoch=a['epoch'], sequence=a['sequence'],
                                browser_display_server_estimate_unix=2010., clock_uncertainty_ms=100.))
            acks.append(dict(acks[1], future_frame_index=9))
            (run / 'display-acks.jsonl').write_text('\n'.join(map(json.dumps, acks)))
            s.summarize(run, [a, b], rows)
            summary = json.loads((run / 'evaluation-summary.json').read_text())
        first = summary['timing']['per_horizon'][0]
        self.assertEqual(summary['timing']['cutoff_to_display_estimate_ms']['n'],2)
        self.assertAlmostEqual(summary['timing']['cutoff_to_display_estimate_ms']['median'],150.)
        self.assertEqual(first['display_n'], 2)
        self.assertEqual(first['display_late_fraction'], .5)
        self.assertAlmostEqual(first['display_lateness_ms_mean'], 75.)
        self.assertEqual(first['display_clock_uncertainty_ms_max'], 5.)
        second = summary['timing']['per_horizon'][1]
        self.assertEqual((second['display_n'], second['display_late_fraction']), (1, 1.))
        self.assertAlmostEqual(second['display_lateness_ms_mean'], 100.)
        self.assertEqual(summary['timing']['per_horizon'][2]['display_n'], 0)
        self.assertIsNone(summary['timing']['per_horizon'][2]['display_late_fraction'])
        driver = summary['timing']['driver_per_horizon'][0]
        self.assertEqual((driver['n'], driver['late_fraction'], driver['lateness_ms_mean']), (1, 1., 250.))
        initial = summary['timing']['initial_history_collection'][0]
        self.assertEqual(initial['driver_history_span_s'], 1.5)
        self.assertAlmostEqual(initial['first_observation_to_first_anchor_s'], 1.9)
        self.assertAlmostEqual(initial['first_observation_to_first_publish_s'], 2.8)


class MetricBoundaryTests(unittest.TestCase):
    def test_only_future_eight_lossless_rgb_frames_scored(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp); p = prediction()
            truth = np.full((256, 448, 3), 64, np.uint8)
            pred = np.repeat(truth[None], 9, axis=0); pred[0] = 255
            path = run / 'prediction.npz'; np.savez(path, prediction=pred, anchor_rgb=truth)
            p.update(raw_file=path.name, raw_sha256=s.digest(path))
            target = run / 'truth.npy'; np.save(target, truth)
            rows = [dict(arrival(p, i / 10), rgb_file=target.name, rgb_sha256=s.digest(target)) for i in range(1, 9)]
            calls = []
            def fake_lpips(metric, a, b, batch):
                calls.append((a.shape, a.dtype, float(a.min()), float(a.max()), batch))
                self.assertTrue(np.array_equal(a, b))
                return [0.] * len(a)
            fake = types.SimpleNamespace(lpips_frames=fake_lpips, ssim_rgb=lambda a, b: float(np.array_equal(a, b)))
            scorer = s.Scorer.__new__(s.Scorer); scorer.run = run; scorer.metric = object()
            with patch.dict(sys.modules, {'measure_miniworld_perceptual': fake}), patch.object(s, 'save_png'):
                result = scorer.video(p, rows, {'published_at_unix': 2001.})
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0][:2], ((8, 256, 448, 3), np.dtype('float32')))
            self.assertAlmostEqual(calls[0][2], 64 / 255., places=7)
            self.assertEqual(result['video']['model'], {'ssim': 1., 'lpips': 0., 'psnr_db': 120.})
            self.assertEqual(len(result['frames']), 8)


if __name__ == '__main__':
    unittest.main()
