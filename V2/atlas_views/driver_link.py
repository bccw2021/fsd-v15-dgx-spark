"""Prediction-only bridge. No future labels or scoring imports in the GPU process."""
from __future__ import annotations
import json
from dataclasses import dataclass
import numpy as np

from .inputs import data_dir, DATASET_FIELDS, RUN, sha


def road_source(source):
    return isinstance(source, str) and (source in ('day', 'night') or source.startswith('ds-'))


@dataclass(frozen=True)
class History:
    key: str
    ids: list
    times: list
    speeds: list
    speed_times: list
    source_sha256: str


def driver_history(source, obs):
    """Pair the 4 group endpoints with CAN observations known at each endpoint."""
    if not road_source(source):
        raise ValueError('单张图片缺少驾驶历史和车速。')
    directory = data_dir(source.removeprefix('ds-'))
    rows = {r['key']:r for r in json.loads((directory/'index.json').read_text())}
    if source in ('day','night'):
        alias = json.loads((RUN/'inputs'/f'{source}.json').read_text())
        row = rows[alias['key']]
        if any(alias[k] != row[k] for k in ('route','folder','sha256','anchor','video_sha256')):
            raise ValueError('演示片段与驾驶数据来源不一致。')
    else:
        row = rows[source[3:]]
    clip = directory/(row['key']+'.npz')
    if sha(clip) != row['sha256']:
        raise ValueError('驾驶片段校验失败。')
    with np.load(clip, allow_pickle=False) as z:
        for key, field in {**DATASET_FIELDS,'K':'K'}.items():
            if not np.array_equal(obs[key],z[field]):
                raise ValueError('驾驶与画面输入不一致。')
        can = z['history_speed_time_s']
    anchor = int(row['anchor'])
    ids = np.array([np.arange(i-6,i+1,2) for i in range(anchor-30,anchor+1,10)]).ravel()
    times, speeds = obs['times'], obs['speeds']
    if (not np.array_equal(ids,obs['ids']) or obs['rgb'].shape != (16,256,448,3)
            or any(x.shape != (16,) or not np.all(np.isfinite(x)) for x in (times,speeds,can))
            or np.any(np.abs(np.diff(times)-np.diff(ids)*.05)>.035)):
        raise ValueError('驾驶需要四组连续历史和对应时间戳。')
    if (np.any(can>times) or np.any(times-can>.1) or np.any(np.diff(can)<0)
            or np.any(speeds<0) or np.any(speeds>70)):
        raise ValueError('驾驶历史车速超时、晚到或无效。')
    return History(row['key'],ids.tolist(),times[3::4].tolist(),speeds[3::4].tolist(),
                   can[3::4].tolist(),row['sha256'])


def predict_shared(model, hist, group_features, calls, anchor, seed):
    """The very same last-layer tensor supplies both consumers, before packing."""
    from V2.model import fingerprint
    if (len(calls)!=16 or len(set(calls))!=16 or len(group_features)!=4
            or group_features[-1] is not anchor):
        raise RuntimeError('截止特征未共用或编码调用次数不符。')
    pred=model.predict(group_features,hist.times,hist.speeds,seed=seed,
                       speed_timestamps=hist.speed_times)
    meta=pred.pop('meta')
    h=fingerprint(anchor)
    if (meta['anchor_data_ptr']!=anchor.data_ptr() or meta['anchor_sha256']!=h
            or meta['feature_shape']!=[1,384,16,28]
            or pred['selected']!=int(np.argmax(pred['scores']))):
        raise RuntimeError('驾驶输入或首选轨迹校验失败。')
    pred.update(available=True, cutoff_frame=hist.ids[-1], key=hist.key,
                history_ids=hist.ids, source_sha256=hist.source_sha256, camera=None,
                shared=dict(call=calls[-1],calls=calls,endpoint_calls=calls[3::4],
                            endpoint_ids=hist.ids[3::4],shape=meta['feature_shape'],
                            sha256=h,same_storage=True,source='Depth Pro 2-S block 12'))
    return pred
