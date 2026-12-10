from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import miniworld_online_source as source


class FakeFrame:
    height, width = source.NATIVE_HW
    def __init__(self):
        y, x = np.indices(source.NATIVE_HW)
        self.image = Image.fromarray(np.stack((x % 256, y % 256, (x + y) % 256), axis=-1).astype(np.uint8))
    def to_image(self): return self.image


class FakeVideo:
    def __init__(self, count=6):
        self.streams = SimpleNamespace(video=[SimpleNamespace(thread_count=0)])
        self.closed = False
        self.count = count
    def decode(self, video=0):
        frame = FakeFrame()
        yield from (frame for _ in range(self.count))
    def close(self): self.closed = True


class Contracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.snapshot = Path(self.temp.name)
        for clip in source.CLIPS.values():
            folder = self.snapshot / 'raw_data' / clip['folder']
            (folder / 'global_pose').mkdir(parents=True)
            (folder / 'processed_log/CAN/speed').mkdir(parents=True)
            (folder / 'video.hevc').write_bytes(b'fake codec; tests inject decoder')
            self.save(folder/'global_pose/frame_times', 100 + np.arange(6) * .05)
            self.save(folder/'processed_log/CAN/speed/t', [99.99, 100.01, 100.09, 100.19])
            self.save(folder/'processed_log/CAN/speed/value', [2., 40., 3., 4.])
    def tearDown(self): self.temp.cleanup()
    def save(self, path, a):
        with path.open('wb') as f: np.save(f, np.asarray(a), allow_pickle=False)

    def test_stride_past_can_geometries_and_end_close(self):
        video = FakeVideo()
        with patch.object(source, '_open_video', return_value=video):
            reader = source.RoadReplay(snapshot=self.snapshot)
            rows = list(reader)
        self.assertEqual([r['frame_index'] for r in rows], [0, 2, 4])
        self.assertEqual([r['speed_mps'] for r in rows], [2., 3., 4.])
        self.assertTrue(video.closed)
        for row in rows:
            self.assertEqual(row['rgb'].shape, (256,448,3))
            self.assertEqual(row['driver_rgb'].shape, (192,256,3))
            self.assertEqual(row['rgb'].dtype, np.uint8)
            self.assertLessEqual(row['speed_timestamp_s'], row['timestamp_s'])
            self.assertFalse(any('future' in k or 'target' in k or 'position' in k for k in row))
        image=FakeFrame().image
        oracle=np.array(image.resize((256,192), Image.Resampling.BILINEAR))
        self.assertTrue(np.array_equal(rows[0]['driver_rgb'],oracle))
        crop,_=source.crop_geometry()
        oracle=np.array(image.crop(crop).resize((448,256), Image.Resampling.BILINEAR))
        self.assertTrue(np.array_equal(rows[0]['rgb'],oracle))
        self.assertTrue(np.array_equal(rows[0]['intrinsic'], np.asarray(reader.metadata['intrinsic'])))

    def test_future_can_values_do_not_change_current_observation(self):
        folder=self.snapshot/'raw_data'/source.CLIPS['day']['folder']
        with patch.object(source, '_open_video', side_effect=lambda _: FakeVideo()):
            with source.RoadReplay(snapshot=self.snapshot) as r: before=r.next_observation()
            self.save(folder/'processed_log/CAN/speed/value',[2.,60.,61.,62.])
            with source.RoadReplay(snapshot=self.snapshot) as r: after=r.next_observation()
        self.assertEqual(before['speed_mps'],after['speed_mps'])
        self.assertEqual(before['speed_timestamp_s'],after['speed_timestamp_s'])
        self.assertTrue(np.array_equal(before['rgb'],after['rgb']))

    def test_restart_and_idempotent_close(self):
        videos=[]
        def opener(_):
            video=FakeVideo();videos.append(video);return video
        with patch.object(source,'_open_video',side_effect=opener):
            reader=source.RoadReplay(snapshot=self.snapshot)
            reader.next_observation();reader.restart('night')
            self.assertTrue(videos[0].closed)
            row=reader.next_observation()
            self.assertEqual(row['frame_index'],0);self.assertEqual(row['clip'],'night')
            reader.close();reader.close()
            with self.assertRaises(StopIteration): reader.next_observation()
        self.assertTrue(videos[-1].closed)

    def test_missing_or_stale_can_closes_without_future_fallback(self):
        folder=self.snapshot/'raw_data'/source.CLIPS['day']['folder']
        for times in ([101.01,101.09,101.19,101.29], [99.,99.1,99.2,99.3]):
            self.save(folder/'processed_log/CAN/speed/t',times)
            with patch.object(source,'_open_video') as opener:
                with self.assertRaises(ValueError): source.RoadReplay(snapshot=self.snapshot)
                opener.assert_not_called()
        self.save(folder/'processed_log/CAN/speed/t',[100.01,100.09,100.19,100.29])
        with patch.object(source,'_open_video',return_value=FakeVideo()):
            with source.RoadReplay(snapshot=self.snapshot) as reader:
                first=reader.next_observation()
                self.assertEqual(first['frame_index'],2)
                self.assertAlmostEqual(first['source_elapsed_s'],.1)
                self.assertEqual(reader.metadata['startup_skipped_even_frames'],1)
                self.assertLessEqual(first['speed_timestamp_s'],first['timestamp_s'])

    def test_unsampled_gap_and_early_decode_end_rejected(self):
        folder=self.snapshot/'raw_data'/source.CLIPS['day']['folder']
        self.save(folder/'global_pose/frame_times',[100.,100.09,100.1,100.15,100.2,100.25])
        video=FakeVideo()
        with patch.object(source,'_open_video',return_value=video):
            reader=source.RoadReplay(snapshot=self.snapshot);reader.next_observation()
            with self.assertRaises(ValueError): reader.next_observation()
        self.assertTrue(video.closed)
        self.save(folder/'global_pose/frame_times',100+np.arange(6)*.05)
        video=FakeVideo(count=3)
        with patch.object(source,'_open_video',return_value=video):
            with source.RoadReplay(snapshot=self.snapshot) as reader:
                reader.next_observation();reader.next_observation()
                with self.assertRaises(ValueError): reader.next_observation()
        self.assertTrue(video.closed)

    def test_no_arbitrary_clip_or_bad_geometry(self):
        with self.assertRaises(ValueError): source.RoadReplay('test',snapshot=self.snapshot)
        with self.assertRaises(ValueError): source.resize_frames(Image.new('RGB',(16,16)))


if __name__=='__main__': unittest.main()
