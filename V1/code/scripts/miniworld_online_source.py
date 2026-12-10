"""Clock-free, sequential raw-road-video reader for the local demonstration.

Only observed RGB and latest-past CAN are emitted. No feature cache, generated
output, global position/orientation, trajectory label or future RGB is loaded.
The caller owns wall-clock pacing, history buffers and model execution.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
import numpy as np
from PIL import Image

from prepare_miniworld_single import NATIVE_HW, NATIVE_INTRINSIC, crop_geometry

REVISION = '78813c0c78c52db1443a0a4e974b5d0fc5a7534d'
CLIPS = {
    'day': {'label': '白天道路 · 已有开发集', 'segment_key': '0c76d1395cabd6d6',
        'route': '99c94dc769b5d96e|2018-08-08--11-11-16',
        'folder': 'Chunk_8/99c94dc769b5d96e|2018-08-08--11-11-16/35',
        'video_sha256_from_export_manifest': '1c81c96ffebeddf47baa7594d104ffba641e0bd47c6e836e5438eaefebb55cee'},
    'night': {'label': '夜间道路 · 已有开发集', 'segment_key': '3a5215e011885ae8',
        'route': 'b0c9d2329ad1606b|2018-08-16--21-52-30',
        'folder': 'Chunk_1/b0c9d2329ad1606b|2018-08-16--21-52-30/5',
        'video_sha256_from_export_manifest': '90dd9dde4f032fda09483c91de68f6f939eb7438430dc2d0cdfee12252327c62'},
}


def snapshot_path():
    for cache in (Path('/cache'), Path.home() / '.cache/huggingface/hub'):
        path = cache / 'datasets--commaai--comma2k19/snapshots' / REVISION
        if path.is_dir():
            return path
    raise FileNotFoundError('Existing local comma2k19 snapshot not found; no download is performed')


def _open_video(path):
    import av
    return av.open(str(path), format='hevc')


def resize_frames(image):
    """Preserve the two trained image geometries, both from the original RGB."""
    if image.size != (NATIVE_HW[1], NATIVE_HW[0]):
        raise ValueError('Raw EON image dimensions differ from the fixed profile')
    image = image.convert('RGB')
    crop, _ = crop_geometry()
    rgb = np.asarray(image.crop(crop).resize((448, 256), Image.Resampling.BILINEAR)).copy()
    driver = np.asarray(image.resize((256, 192), Image.Resampling.BILINEAR)).copy()
    return rgb, driver


def driver_intrinsic():
    # The old driver uses a whole-frame, slightly anisotropic resize. This is a
    # nominal image-space matrix for display; no vehicle calibration is implied.
    sx, sy = 256 / NATIVE_HW[1], 192 / NATIVE_HW[0]
    affine = np.array([[sx, 0., (sx - 1) / 2], [0., sy, (sy - 1) / 2], [0., 0., 1.]])
    return affine @ NATIVE_INTRINSIC


class RoadReplay:
    """One independent sequential decoder. Rebuild/restart when changing clips.

    next_observation() returns even frames at about 10 Hz without sleeping.
    Leading even frames with no usable past CAN are explicitly skipped; the
    original frame numbers and source-clock origin are retained in metadata.
    Exhaustion raises StopIteration. Missing/stale CAN, a native timestamp gap,
    image-size mismatch or decode/timestamp mismatch raises explicitly and
    closes this decoder. This object is not thread safe.
    """
    def __init__(self, clip='day', *, snapshot=None):
        self._snapshot = Path(snapshot) if snapshot is not None else snapshot_path()
        self._container = None
        self._frames = None
        self._next_index = 0
        self.metadata = {}
        self.restart(clip)

    def restart(self, clip=None):
        self.close()
        clip = clip if clip is not None else self.clip
        if clip not in CLIPS:
            raise ValueError('Choose an existing development clip: day or night')
        self.clip = clip
        descriptor = CLIPS[clip]
        directory = self._snapshot / 'raw_data' / descriptor['folder']
        video_path = directory / 'video.hevc'
        if not video_path.is_file():
            raise FileNotFoundError('Expected already-extracted local HEVC: ' + str(video_path))
        metadata_hashes = {}
        def array(name):
            raw = (directory / name).read_bytes()
            metadata_hashes[name] = hashlib.sha256(raw).hexdigest()
            return np.asarray(np.load(io.BytesIO(raw), allow_pickle=False), dtype=np.float64).reshape(-1)
        self._times = array('global_pose/frame_times')
        self._can_times = array('processed_log/CAN/speed/t')
        self._can_values = array('processed_log/CAN/speed/value')
        if (not len(self._times) or not len(self._can_times) or len(self._can_times) != len(self._can_values)
                or any(not np.isfinite(x).all() for x in (self._times, self._can_times, self._can_values))
                or np.any(np.diff(self._times) <= 0) or np.any(np.diff(self._can_times) < 0)
                or np.any((self._can_values < 0) | (self._can_values > 70))):
            raise ValueError('Invalid frame timestamps or CAN metadata')
        even = np.arange(0, len(self._times), 2)
        can_indices = np.searchsorted(self._can_times, self._times[even], side='right') - 1
        ages = self._times[even] - self._can_times[can_indices.clip(0)]
        eligible = even[(can_indices >= 0) & (ages >= 0) & (ages <= .1)]
        if not len(eligible):
            raise ValueError('No even frame has a usable past CAN sample')
        self._first_emitted_index = int(eligible[0])
        crop, affine = crop_geometry()
        self._intrinsic = affine @ NATIVE_INTRINSIC
        self._driver_intrinsic = driver_intrinsic()
        self.metadata = {
            'schema': 'miniworld-online-raw-road-source-v1', 'clip': clip, **descriptor,
            'partition': 'dev', 'split': 'val', 'snapshot_revision': REVISION,
            'recording_day': descriptor['route'].split('|')[1][:10],
            'source_video_path': str(video_path), 'source_directory': str(directory),
            'source_video_bytes': video_path.stat().st_size, 'video_digest_recomputed': False,
            'metadata_sha256': metadata_hashes, 'native_hw': list(NATIVE_HW),
            'video_rgb_hw': [256, 448], 'driver_rgb_hw': [192, 256], 'crop_ltrb': list(crop),
            'intrinsic': self._intrinsic.tolist(), 'driver_intrinsic': self._driver_intrinsic.tolist(),
            'intrinsic_status': 'Nominal upstream EON K transformed by PIL pixel-center resize; no per-frame calibration or vehicle extrinsics',
            'native_frame_timestamps': len(self._times), 'native_stride': 2,
            'nominal_native_fps': 20., 'nominal_output_fps': 10.,
            'first_timestamp_s': float(self._times[0]), 'last_timestamp_s': float(self._times[-1]),
            'first_emitted_frame_index': self._first_emitted_index,
            'first_emitted_timestamp_s': float(self._times[self._first_emitted_index]),
            'startup_skipped_even_frames': self._first_emitted_index // 2,
            'duration_s': float(self._times[-1] - self._times[0]),
            'timestamp_note': 'Per-frame boot timestamps aligned to HEVC decode order; shutter exposure metadata unavailable',
            'can_policy': 'Latest sample at or before each emitted frame, maximum age 0.1 s',
            'pacing': 'No sleeps or wall-clock reinterpretation; caller paces using source_elapsed_s',
            'available_clips': {name: {**desc, 'source_video_path': str(self._snapshot / 'raw_data' / desc['folder'] / 'video.hevc')}
                                for name, desc in CLIPS.items()},
            'source_is_recorded': True, 'new_heldout_evaluation': False,
            'cached_uve_or_prediction_loaded': False, 'future_labels_loaded': False,
        }
        try:
            self._container = _open_video(video_path)
            self._container.streams.video[0].thread_count = 2
            self._frames = iter(self._container.decode(video=0))
            self._next_index = 0
        except BaseException:
            self.close()
            raise
        return self

    def next_observation(self):
        if self._container is None:
            raise StopIteration
        try:
            while True:
                try:
                    frame = next(self._frames)
                except StopIteration:
                    if self._next_index != len(self._times):
                        raise ValueError(f'Decoder ended at {self._next_index}, timestamps contain {len(self._times)} frames')
                    self.close()
                    raise
                index = self._next_index
                self._next_index += 1
                if index >= len(self._times):
                    raise ValueError('Decoded a frame without a corresponding source timestamp')
                timestamp = float(self._times[index])
                if index and not .025 <= timestamp - self._times[index - 1] <= .075:
                    raise ValueError('Native frame timestamp discontinuity; reset caller histories')
                if (frame.height, frame.width) != NATIVE_HW:
                    raise ValueError('Unexpected raw camera resolution')
                if index % 2 or index < self._first_emitted_index:
                    continue
                can_index = int(np.searchsorted(self._can_times, timestamp, side='right')) - 1
                if can_index < 0:
                    raise ValueError('No past CAN speed; future substitution is prohibited')
                speed_time = float(self._can_times[can_index])
                if not 0 <= timestamp - speed_time <= .1:
                    raise ValueError('Past CAN speed is stale; reset caller histories')
                rgb, driver_rgb = resize_frames(frame.to_image())
                return {'frame_index': index, 'timestamp_s': timestamp,
                    'source_elapsed_s': timestamp - float(self._times[0]),
                    'rgb': rgb, 'driver_rgb': driver_rgb,
                    'speed_mps': float(self._can_values[can_index]), 'speed_timestamp_s': speed_time,
                    'intrinsic': self._intrinsic.copy(), 'driver_intrinsic': self._driver_intrinsic.copy(),
                    'route': self.metadata['route'], 'clip': self.clip,
                    'source_id': f"{self.metadata['segment_key']}-frame-{index:06d}"}
        except BaseException:
            self.close()
            raise

    def close(self):
        container, self._container = self._container, None
        self._frames = None
        if container is not None:
            container.close()

    def __enter__(self): return self
    def __exit__(self, *args): self.close()
    def __iter__(self): return self
    def __next__(self): return self.next_observation()
