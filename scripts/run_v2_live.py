"""Stream causal V2 predictions over a wall-clock replay of one raw front camera."""
from __future__ import annotations

import argparse
from collections import OrderedDict, deque
import json
import os
from pathlib import Path
import shutil
import signal
import threading
import time
import traceback

import numpy as np
from PIL import Image

from miniworld_online_source import CLIPS, RoadReplay


def json_file(path, data):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(temporary, path)


def jpeg(path, array):
    temporary = path.with_name(path.name + '.tmp')
    Image.fromarray(array).save(temporary, format='JPEG', quality=87)
    os.replace(temporary, path)


def read_control(run, default):
    try:
        cmd = json.loads((run/'control.json').read_text())
    except FileNotFoundError:
        return default
    revision = cmd.get('revision')
    if cmd.get('clip') not in CLIPS or type(revision) is not int or revision < 0:
        raise ValueError('Invalid playback control')
    return cmd['clip'], revision


class LiveSession:
    """One replay producer, one GPU consumer. Only the producer may expose new observations."""
    def __init__(self, run, clip, stop):
        self.run, self.stop = run, stop
        self.session = str(time.time_ns())
        self.live_sequence = int(time.time()*10000)
        self.initial = (clip, 0)
        self.identity = read_control(run, self.initial)
        self.cond = threading.Condition()
        self.buffer = OrderedDict()
        self.live_files = deque()
        self.items = deque()
        self.last_cutoff = None
        self.published = None
        self.ready = False
        self.fatal = None
        self.state = dict(status='loading', message='加载 V2 权重', clip=self.identity[0],
                          revision=self.identity[1], round=0, live=None, latest=None, completed=0,
                          session=self.session, source='comma2k19', model='V2', playback_rate=1.0,
                          in_flight=None, discarded_on_restart=0)
        for name in ('items','live'):
            (run/name).mkdir(exist_ok=True)
        self.save()

    def save(self):
        self.state['updated_unix'] = time.time()
        json_file(self.run/'state.json', self.state)

    def begin(self, identity, source):
        with self.cond:
            self.identity = identity
            self.buffer.clear()
            self.last_cutoff = None
            self.published = None
            self.state.update(clip=identity[0], revision=identity[1], round=self.state['round']+1,
                              route=source['route'], duration_s=source['duration_s'],
                              latest=None, live=None, in_flight=None,
                              status='warming' if self.ready else 'loading',
                              message='收集前视历史帧' if self.ready else '加载 V2 权重')
            self.save()
            self.cond.notify_all()

    def pair(self):
        """Pair the published prediction only with observed frames from its playback round."""
        detail = self.state['latest']
        if detail is None or detail['truth_count'] == 8:
            return
        anchor = detail['anchor_frame_index']
        count = detail['truth_count']
        for j in range(count+1, 9):
            candidate = self.buffer.get(anchor + 2*j)
            if candidate is None:
                # A frame already passed, or arrived at the wrong source time.
                if self.buffer and next(reversed(self.buffer)) >= anchor + 2*j:
                    detail['pair_status'] = 'missing'
                break
            error = candidate['timestamp_s'] - self.published['anchor_stamp'] - j/10.
            if abs(error) > .025:
                detail['pair_status'] = 'missing'
                break
            self.published['truth'][j-1] = candidate['rgb']
            detail['match_error_ms'].append(error*1000)
            detail['target_frame_indices'].append(candidate['frame_index'])
            detail['truth_count'] = j
        if detail['truth_count'] == count:
            return
        image = np.concatenate(self.published['truth'], axis=1)
        # Version the file to keep previously advertised URLs accurate.
        name = f"truth-{detail['truth_count']}.jpg"
        jpeg(self.run/'items'/detail['id']/name, image)
        detail['urls']['truth'] = f"/items/{detail['id']}/{name}"
        detail['matched'] = detail['truth_count'] == 8
        if detail['matched']:
            detail['pair_status'] = 'matched'

    def observe(self, row, due):
        self.live_sequence += 1
        name = f'{self.live_sequence}.jpg'
        path = self.run/'live'/name
        jpeg(path, row['rgb'])
        row.pop('driver_rgb', None)
        row['due_monotonic'] = due
        with self.cond:
            idx = row['frame_index']
            self.buffer[idx] = row
            if len(self.buffer) > 150:
                self.buffer.popitem(last=False)
            self.live_files.append(path)
            if len(self.live_files) > 120:
                self.live_files.popleft().unlink(missing_ok=True)
            self.state['live'] = dict(frame_index=idx, time_s=row['source_elapsed_s'],
                                      speed_mps=row['speed_mps'], url=f'/live/{name}',
                                      clock_lateness_s=max(0., time.monotonic()-due))
            self.pair()
            self.save()
            self.cond.notify_all()

    def produce(self):
        try:
            while not self.stop.is_set():
                identity = read_control(self.run, self.initial)
                with RoadReplay(clip=identity[0]) as replay:
                    self.begin(identity, replay.metadata)
                    origin = None
                    for row in replay:
                        if origin is None:
                            origin = time.monotonic() - row['source_elapsed_s']
                        due = origin + row['source_elapsed_s']
                        if self.stop.wait(max(0.,due-time.monotonic())):
                            return
                        if read_control(self.run, self.initial) != identity:
                            break
                        self.observe(row, due)
        except Exception as exc:
            traceback.print_exc()
            self.fail(exc)

    def fail(self, exc):
        with self.cond:
            self.fatal = str(exc)
            self.state.update(status='error', message=f'运行失败：{exc}')
            self.save()
            self.stop.set()
            self.cond.notify_all()

    def next_window(self):
        from V2.model import history_groups
        with self.cond:
            while not self.stop.is_set():
                if self.buffer:
                    anchor = next(reversed(self.buffer))
                    if anchor >= 36 and anchor != self.last_cutoff:
                        ids = [i for group in history_groups(anchor) for i in group]
                        if all(i in self.buffer for i in ids):
                            past = {i:self.buffer[i] for i in ids}
                            previous, self.last_cutoff = self.last_cutoff, anchor
                            skipped = 0 if previous is None else (anchor-previous)//2-1
                            self.state['in_flight'] = dict(anchor_frame_index=anchor,
                                                           anchor_time_s=past[anchor]['source_elapsed_s'])
                            self.state.update(status='running',message='正在生成下一组未来八帧')
                            self.save()
                            return self.state['round'], anchor, past, skipped
                self.cond.wait(.25)
        return None

    def publish(self, epoch, anchor, past, skipped, arrays, meta):
        anchor_row = past[anchor]
        item_id = f"{self.session}-{anchor_row['clip']}-{epoch}-{anchor}"
        path = self.run/'items'/item_id
        path.mkdir()
        jpeg(path/'prediction.jpg', np.concatenate(arrays['prediction'][1:], axis=1))
        jpeg(path/'anchor.jpg', arrays['anchor_rgb'])
        trace = meta['shared_feature_trace']
        shared = trace['mapper_same_tensor'] and trace['driver_input_sha256'] == trace['anchor_sha256']
        with self.cond:
            if epoch != self.state['round'] or self.stop.is_set():
                shutil.rmtree(path)
                self.state['discarded_on_restart'] += 1
                return
            self.state['latest'] = dict(
                id=item_id, clip=anchor_row['clip'], round=epoch, revision=self.state['revision'],
                anchor_frame_index=anchor, anchor_time_s=anchor_row['source_elapsed_s'],
                compute_s=meta['primary_compute_seconds'], skipped=skipped,
                driver={key:meta['driver'][key] for key in ('trajectories','scores','selected')},
                shared=shared, anchor_encode_call=trace['anchor_encode_call'],
                wan_rgb_encoder_calls=trace['wan_rgb_encoder_calls_primary'],
                urls=dict(prediction=f'/items/{item_id}/prediction.jpg',anchor=f'/items/{item_id}/anchor.jpg',truth=None),
                truth_count=0, matched=False, pair_status='waiting', target_frame_indices=[], match_error_ms=[])
            self.published = dict(anchor_stamp=anchor_row['timestamp_s'],
                                  truth=np.zeros((8,256,448,3),dtype=np.uint8))
            self.pair()
            detail = self.state['latest']
            latency = time.monotonic() - anchor_row['due_monotonic']
            detail.update(publish_latency_s=latency, expired=latency>=.8,
                          lateness_s=[max(0.,latency-i/10.) for i in range(1,9)],
                          all_future_targets_late=latency>=.8)
            self.state['in_flight'] = None
            self.state['completed'] += 1
            self.save()
            self.items.append(path)
            if len(self.items) > 24:
                shutil.rmtree(self.items.popleft())
            if self.state['completed'] == 1:
                print(f'V2 prediction published: {item_id}, {latency:.3f}s',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--clip', choices=CLIPS, default='day')
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    for sig in (signal.SIGTERM,signal.SIGINT):
        signal.signal(sig, lambda *_:stop.set())
    session = LiveSession(args.run, args.clip, stop)
    reader = threading.Thread(target=session.produce, name='v2-road-clock', daemon=True)
    reader.start()
    try:
        from V2.model import SharedModel
        model = SharedModel()
        with session.cond:
            session.ready = True
        while not stop.is_set():
            window = session.next_window()
            if window is None:
                break
            epoch, anchor, past, skipped = window
            # The sealed model receives exactly the fixed historical observations.
            arrays, meta = model.predict(past, anchor, seed=17, with_reference=False)
            session.publish(epoch, anchor, past, skipped, arrays, meta)
        if session.fatal:
            raise RuntimeError(session.fatal)
    except Exception as exc:
        session.fail(exc)
        raise
    finally:
        stop.set()
        reader.join(timeout=3)


if __name__ == '__main__':
    main()
