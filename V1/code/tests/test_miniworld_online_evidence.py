import importlib.util
from pathlib import Path
import tempfile
import unittest
import zipfile

SOURCE = Path(__file__).resolve().parents[1] / 'scripts/build_miniworld_online_evidence.py'
spec = importlib.util.spec_from_file_location('online_evidence', SOURCE)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class EvidenceTests(unittest.TestCase):
    def test_complete_exposure_has_no_holdout(self):
        routes = {'car|2018-08-08--10-00-00', 'car|2018-08-09--10-00-00'}
        self.assertEqual(m.common_unexposed(routes, routes, set())['route_count'], 0)

    def test_same_day_other_route_is_not_independent(self):
        routes = {'car|2018-08-08--10-00-00', 'car|2018-08-08--20-00-00', 'car|2018-08-09--10-00-00'}
        got = m.common_unexposed(routes, {'car|2018-08-08--10-00-00'}, {'2018-08-08'})
        self.assertEqual(got['routes'], ['car|2018-08-09--10-00-00'])

    def test_eval_partition_precedes_legacy_val(self):
        self.assertEqual(m.partition({'split': 'val', 'eval_partition': 'test'}), 'test')
        self.assertEqual(m.partition({'split': 'train'}), 'train')

    def test_candidate_path_aliases_keep_identity(self):
        c = {'path': '/work/runs/x.pt', 'sha256': 'a' * 64, 'step': 2304, 'extra': {}}
        self.assertEqual(m.candidate_identity(c), {'path': 'runs/x.pt', 'sha256': 'a' * 64, 'step': 2304})

    def test_archive_presence_without_payload_read(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d); (base / 'raw_data').mkdir()
            folder = 'Chunk_1/car|2018-08-08--10-00-00/1'
            with zipfile.ZipFile(base / 'raw_data/Chunk_1.zip', 'w') as z:
                for name in ('video.hevc', 'global_pose/frame_times', 'processed_log/CAN/speed/t', 'processed_log/CAN/speed/value'):
                    z.writestr(folder + '/' + name, b'not a valid payload; must never decode')
            records, archives = m.archive_inventory(base)
            self.assertTrue(records[0]['observation_members_present'])
            self.assertEqual(len(archives[0]['central_directory_metadata_sha256']), 64)

    def test_public_unreachable_is_not_undisclosed(self):
        lookups = {row[0]: row for row in m.LOOKUPS}
        self.assertEqual(lookups['tesla_shared_features_post'][2], '无法访问')
        self.assertNotIn('未披露', lookups['tesla_shared_features_post'][3])

    def test_no_old_output_write(self):
        with self.assertRaises(ValueError):
            m.build(out=Path('/tmp/old-experiment'))


if __name__ == '__main__':
    unittest.main()
