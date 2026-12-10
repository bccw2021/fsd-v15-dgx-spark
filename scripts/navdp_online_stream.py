"""Delayed-label replay primitives. The source remains recorded training data."""
from collections import defaultdict, deque
import numpy as np


def make_plan(dataset, limit):
    """Interleave complete camera episodes across scenes, preserving local time.

    Each stream starts its own clock. tick concatenates recorded frame indexes;
    it is a simulator clock, not a shared timestamp across unrelated scenes.
    Eligible starts come from the existing, offline-filtered training manifest.
    """
    if limit <= 0:
        raise ValueError('A finite positive replay budget is required')
    by_record = defaultdict(list)
    for index, (row, start) in enumerate(dataset.items):
        by_record[row].append((start, index))
    scenes = defaultdict(list)
    for row, record in enumerate(dataset.records):
        if record['split'] != 'train':
            raise ValueError('Validation data cannot enter the replay stream')
        scenes[record['scene']].append(row)
    queues = {s: deque(sorted(rows, key=lambda r: (
        dataset.records[r]['episode'], dataset.records[r]['camera']))) for s, rows in scenes.items()}
    offset, result = 0, []
    while any(queues.values()):
        for scene in sorted(queues):
            if not queues[scene]:
                continue
            row = queues[scene].popleft()
            record = dataset.records[row]
            for start, index in sorted(by_record[row]):
                ready = start + dataset.horizon
                if ready >= record['frames']:
                    raise ValueError('Label would cross an episode boundary')
                result.append({'index': index, 'record': row, 'anchor': start,
                               'available_frame': ready, 'tick': offset + ready,
                               'token': f"{record['path']}:{start}", 'scene': scene})
                if len(result) == limit:
                    return result
            offset += record['frames']
    return result


def load_matured(dataset, event, tick):
    row, start = dataset.items[event['index']]
    record = dataset.records[row]
    if record['split'] != 'train' or row != event['record'] or start != event['anchor']:
        raise ValueError('Replay sample identity/split mismatch')
    if (tick < event['tick'] or event['available_frame'] < start + dataset.horizon
            or event['available_frame'] >= record['frames']):
        raise ValueError('Future labels have not arrived in this episode')
    sample = dataset[event['index']]
    if sample['token'] != event['token']:
        raise ValueError('Replay token mismatch')
    return sample


class ReplayMemory:
    """Bounded reservoir of historical training windows, with resumable RNG."""
    def __init__(self, initial, capacity, seed):
        if not initial or len(set(initial)) != len(initial) or len(initial) > capacity:
            raise ValueError('Historical memory must contain unique, bounded indexes')
        self.indices = list(initial)
        self.capacity = capacity
        self.seen = len(initial)
        self.rng = np.random.default_rng(seed)

    def sample(self, n):
        if not 0 < n <= len(self.indices):
            raise ValueError('Insufficient historical memory')
        return [self.indices[i] for i in self.rng.choice(len(self.indices), n, replace=False)]

    def add(self, indexes):
        for index in indexes:
            self.seen += 1
            if len(self.indices) < self.capacity:
                self.indices.append(index)
            else:
                slot = int(self.rng.integers(self.seen))
                if slot < self.capacity:
                    self.indices[slot] = index

    def state_dict(self):
        return {'indices': list(self.indices), 'capacity': self.capacity,
                'seen': self.seen, 'rng': self.rng.bit_generator.state}

    def load_state_dict(self, state):
        if state['capacity'] != self.capacity:
            raise ValueError('Replay capacity changed')
        self.indices = list(state['indices']); self.seen = state['seen']
        self.rng.bit_generator.state = state['rng']


def validation_regressed(current, initial, relative_limit):
    return any(current[k] > initial[k] * (1 + relative_limit)
               for k in ['top1_ADE_m', 'top1_FDE_m'])
